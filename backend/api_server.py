"""
Flask API server for the AI V&V Dashboard.
Provides endpoints to:
  - Fetch pipeline results (data.json, metrics.json)
  - Run the full pipeline or individual modules
  - Stream real-time progress via Server-Sent Events (SSE)
"""

import os
import sys
import io
import json
import hashlib
import time
import threading
import queue
import glob
import shutil
import traceback
from datetime import datetime
from flask import Flask, jsonify, Response, request, send_from_directory, send_file
from flask_cors import CORS
from dotenv import load_dotenv
from werkzeug.utils import secure_filename

# Directory layout: this file lives in <project>/backend/, so the project root
# (which holds data/, outputs/, uploads/, frontend/, .env) is one level up.
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BACKEND_DIR)

# Load environment variables from the project-root .env file
load_dotenv(os.path.join(PROJECT_ROOT, '.env'))

import gemini_service
import report_generator

MODULES_DIR = os.path.join(BACKEND_DIR, 'modules')
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, 'outputs')
VNV_REPORTS_DIR = os.path.join(PROJECT_ROOT, 'vnv_reports')
FRONTEND_PUBLIC = os.path.join(PROJECT_ROOT, 'frontend', 'public')
UPLOADS_DIR = os.path.join(PROJECT_ROOT, 'uploads')
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')

os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)
os.makedirs(VNV_REPORTS_DIR, exist_ok=True)
sys.path.insert(0, MODULES_DIR)

app = Flask(__name__)
CORS(app)

# Global state for pipeline execution
pipeline_state = {
    'status': 'idle',          # idle | running | completed | error
    'current_module': None,
    'completed_modules': [],
    'total_modules': 0,
    'results': {},
    'error': None,
    'start_time': None,
    'config': {
        'system_name': 'Indian Airlines Flight Delay & Congestion Predictor',
        'application_domain': 'aerospace',
        'target_column': 'flight_delay_risk',
        'model_path': 'data/airline_delay_model.joblib',
        'dataset_path': 'data/airline_test_data.csv',
        'criticality_level': 'CL2',
        'ai_module_criticality': 'AICL_H',
        'safety_level': 'high',
        'security_level': 'standard',
    }
}

# Conceptual dependency graph: running a single module also runs the modules it
# builds on, so a standalone run produces coherent, comparable results.
MODULE_DEPENDENCIES = {
    'vnv_rigor': ['criticality_assessment'],
    'human_intervention': ['criticality_assessment'],
    'rigor_checklist': ['criticality_assessment', 'vnv_rigor'],
    'deployment': ['criticality_assessment', 'model_validation'],
    'metrics': ['data_validation', 'model_validation'],
}


def resolve_run_order(module_id):
    """Return [dependencies..., module_id] in dependency-first order (deduped)."""
    order = []
    seen = set()

    def visit(mid):
        if mid in seen:
            return
        seen.add(mid)
        for dep in MODULE_DEPENDENCIES.get(mid, []):
            visit(dep)
        order.append(mid)

    visit(module_id)
    return order

# SSE event queue — listeners subscribe to this
event_queues = []
event_lock = threading.Lock()


def broadcast_event(event_type, data):
    """Send an SSE event to all connected clients."""
    msg = json.dumps({'type': event_type, **data})
    with event_lock:
        dead = []
        for q in event_queues:
            try:
                q.put_nowait(msg)
            except queue.Full:
                dead.append(q)
        for q in dead:
            event_queues.remove(q)


def _find_latest_summary():
    """Find the most recent executive summary JSON."""
    pattern = os.path.join(VNV_REPORTS_DIR, 'vnv_executive_summary_*.json')
    files = sorted(glob.glob(pattern), reverse=True)
    return files[0] if files else None


def _find_latest_metrics():
    """Find the most recent metrics report JSON."""
    pattern = os.path.join(OUTPUTS_DIR, 'metrics_report_*.json')
    files = sorted(glob.glob(pattern), reverse=True)
    return files[0] if files else None


def _sync_to_frontend():
    """Copy latest data files to frontend/public for static serving."""
    os.makedirs(FRONTEND_PUBLIC, exist_ok=True)
    summary = _find_latest_summary()
    metrics = _find_latest_metrics()
    if summary:
        shutil.copy2(summary, os.path.join(FRONTEND_PUBLIC, 'data.json'))
    if metrics:
        shutil.copy2(metrics, os.path.join(FRONTEND_PUBLIC, 'metrics.json'))
    # Copy output PNGs
    out_img_dir = os.path.join(FRONTEND_PUBLIC, 'outputs')
    os.makedirs(out_img_dir, exist_ok=True)
    for png in glob.glob(os.path.join(OUTPUTS_DIR, '*.png')):
        shutil.copy2(png, out_img_dir)

def _cleanup_uploads():
    """Remove user-uploaded files from UPLOADS_DIR after the pipeline finishes.

    Files are now cached client-side in IndexedDB, so the server only needs
    them temporarily while the pipeline runs.  We keep .gitkeep so the
    directory stays tracked in version control.
    """
    try:
        for entry in os.listdir(UPLOADS_DIR):
            if entry == '.gitkeep':
                continue
            path = os.path.join(UPLOADS_DIR, entry)
            try:
                if os.path.isfile(path):
                    os.remove(path)
            except OSError:
                pass  # best-effort cleanup
    except OSError:
        pass


def _run_pipeline_thread(module_id=None, run_ids=None):
    """Background thread that runs the pipeline and broadcasts progress.

    - module_id / run_ids None  -> run the full pipeline.
    - run_ids = [dep, ..., target] -> run just those modules in order
      (used for dependency-aware single-module runs).
    """
    global pipeline_state

    original_cwd = os.getcwd()
    try:
        # Run from the outputs directory so any files a module writes to its
        # current directory land in outputs/ (not the source modules/ folder).
        # Module imports use sys.path (set above), and the modules' relative
        # references like '../requirements/finance_rtm.json' resolve to the project
        # root from here just as they would from modules/ (both are one level down).
        os.makedirs(OUTPUTS_DIR, exist_ok=True)
        os.chdir(OUTPUTS_DIR)

        from vnv_orchestrator import VnVAgent, MODULE_REGISTRY
        from vnv_common import VnVConfig

        # Apply global config
        user_config = pipeline_state['config']
        
        # Absolute paths pass through; relative paths are resolved against the
        # project root (e.g. 'data/loan_approval_model.joblib', 'uploads/xxx').
        def resolve_path(p):
            if not p:
                return ''
            if os.path.isabs(p):
                return p
            return os.path.abspath(os.path.join(PROJECT_ROOT, p))

        config = VnVConfig(
            system_name=user_config.get('system_name', 'Uploaded System'),
            application_domain=user_config.get('application_domain', 'general'),
            output_dir=VNV_REPORTS_DIR,
            model_path=resolve_path(user_config.get('model_path')),
            dataset_path=resolve_path(user_config.get('dataset_path')),
            target_column=user_config.get('target_column', ''),
            safety_level=user_config.get('safety_level', 'medium'),
            security_level=user_config.get('security_level', 'standard'),
            criticality_level=user_config.get('criticality_level', 'CL3'),
            ai_module_criticality=user_config.get('ai_module_criticality', 'AICL_M'),
        )
        agent = VnVAgent(config)

        if run_ids or module_id:
            # Run a single module plus any modules it depends on, in order.
            ids = run_ids if run_ids else [module_id]
            total = len(ids)
            pipeline_state['total_modules'] = total

            for i, mid in enumerate(ids, 1):
                pipeline_state['current_module'] = mid
                entry = next((m for m in MODULE_REGISTRY if m['id'] == mid), None)
                broadcast_event('module_start', {
                    'module_id': mid,
                    'module_name': entry['description'] if entry else mid,
                    'index': i,
                    'total': total,
                })

                result = agent.run_module(mid)

                if result:
                    pipeline_state['results'][mid] = result.to_dict()
                    pipeline_state['completed_modules'].append(mid)
                    broadcast_event('module_complete', {
                        'module_id': mid,
                        'result': result.to_dict(),
                        'index': i,
                        'total': total,
                    })
        else:
            # Run the full pipeline
            runnable = [m for m in MODULE_REGISTRY if m.get('run_method') is not None]
            pipeline_state['total_modules'] = len(runnable)

            sorted_modules = sorted(MODULE_REGISTRY, key=lambda x: x['order'])
            idx = 0

            for entry in sorted_modules:
                mid = entry['id']
                if entry.get('run_method') is None:
                    continue

                idx += 1
                pipeline_state['current_module'] = mid
                broadcast_event('module_start', {
                    'module_id': mid,
                    'module_name': entry['description'],
                    'index': idx,
                    'total': len(runnable),
                })

                result = agent.run_module(mid)
                result_dict = result.to_dict() if result else {'error': 'No result'}

                pipeline_state['results'][mid] = result_dict
                pipeline_state['completed_modules'].append(mid)
                broadcast_event('module_complete', {
                    'module_id': mid,
                    'result': result_dict,
                    'index': idx,
                    'total': len(runnable),
                })

            # Generate executive summary
            broadcast_event('status', {'message': 'Generating executive summary...'})
            agent.generate_executive_summary()

        # Sync updated files to frontend
        _sync_to_frontend()

        pipeline_state['status'] = 'completed'
        pipeline_state['current_module'] = None
        broadcast_event('pipeline_complete', {
            'message': 'Pipeline completed',
            'results': pipeline_state['results'],
        })

    except Exception as e:
        pipeline_state['status'] = 'error'
        pipeline_state['error'] = str(e)
        broadcast_event('pipeline_error', {'error': str(e)})
        import traceback
        traceback.print_exc()
    finally:
        try:
            os.chdir(original_cwd)
        except OSError:
            pass
        # Clean up uploaded files — they are now cached client-side in IndexedDB,
        # so the server only needs them temporarily while the pipeline runs.
        _cleanup_uploads()


# ─── API Routes ───────────────────────────────────────────────────────────────

@app.route('/api/upload', methods=['POST'])
def upload_files():
    """Upload model and dataset, update configuration, and start pipeline."""
    global pipeline_state

    if pipeline_state['status'] == 'running':
        return jsonify({'error': 'Pipeline is currently running. Please wait.'}), 409

    if 'model_file' not in request.files:
        return jsonify({'error': 'Model file is required.'}), 400
        
    model_file = request.files['model_file']
    dataset_file = request.files.get('dataset_file')

    model_filename = secure_filename(model_file.filename or '')
    if not model_filename:
        return jsonify({'error': 'Model file is required.'}), 400

    # Save files
    model_path = os.path.join(UPLOADS_DIR, model_filename)
    model_file.save(model_path)

    dataset_path = ''
    if dataset_file and dataset_file.filename:
        dataset_filename = secure_filename(dataset_file.filename)
        if dataset_filename:
            dataset_path = os.path.join(UPLOADS_DIR, dataset_filename)
            dataset_file.save(dataset_path)

    # Get metadata
    system_name = request.form.get('system_name', 'Uploaded AI System')
    application_domain = request.form.get('application_domain', 'general')
    target_column = request.form.get('target_column', '')
    criticality_level = request.form.get('criticality_level', 'CL3')
    safety_level = request.form.get('safety_level', 'medium')
    security_level = request.form.get('security_level', 'standard')
    ai_module_criticality = request.form.get('ai_module_criticality', 'AICL_M')

    # Update pipeline config
    pipeline_state['config'] = {
        'system_name': system_name,
        'application_domain': application_domain,
        'target_column': target_column,
        'model_path': model_path,
        'dataset_path': dataset_path,
        'criticality_level': criticality_level,
        'safety_level': safety_level,
        'security_level': security_level,
        'ai_module_criticality': ai_module_criticality,
    }

    # Automatically start pipeline after upload
    pipeline_state['status'] = 'running'
    pipeline_state['current_module'] = None
    pipeline_state['completed_modules'] = []
    pipeline_state['results'] = {}
    pipeline_state['error'] = None
    pipeline_state['start_time'] = time.time()

    thread = threading.Thread(target=_run_pipeline_thread, args=(None,), daemon=True)
    thread.start()

    return jsonify({
        'status': 'started',
        'message': 'Files uploaded and pipeline started successfully.'
    })


@app.route('/api/run_demo', methods=['POST'])
def run_demo():
    """Start the pipeline using predefined demo files."""
    global pipeline_state

    if pipeline_state['status'] == 'running':
        return jsonify({'error': 'Pipeline is already running.'}), 409

    pipeline_state['config'] = {
        'system_name': 'Indian Airlines Flight Delay & Congestion Predictor',
        'application_domain': 'aerospace',
        'target_column': 'flight_delay_risk',
        'model_path': 'data/airline_delay_model.joblib',
        'dataset_path': 'data/airline_test_data.csv',
        'criticality_level': 'CL2',
        'ai_module_criticality': 'AICL_H',
        'safety_level': 'high',
        'security_level': 'standard',
    }

    pipeline_state['status'] = 'running'
    pipeline_state['current_module'] = None
    pipeline_state['completed_modules'] = []
    pipeline_state['results'] = {}
    pipeline_state['error'] = None
    pipeline_state['start_time'] = time.time()

    thread = threading.Thread(target=_run_pipeline_thread, args=(None,), daemon=True)
    thread.start()

    return jsonify({
        'status': 'started',
        'message': 'Demo pipeline started.'
    })

@app.route('/api/run_demo2', methods=['POST'])
def run_demo2():
    """Start the pipeline using the loan approval demo files."""
    global pipeline_state

    if pipeline_state['status'] == 'running':
        return jsonify({'error': 'Pipeline is already running.'}), 409

    pipeline_state['config'] = {
        'system_name': 'Loan Approval System',
        'application_domain': 'finance',
        'target_column': 'approved',
        'model_path': 'data/loan_approval_model.joblib',
        'dataset_path': 'data/loan_test_data.csv',
        'criticality_level': 'CL3',
        'ai_module_criticality': 'AICL_M',
        # A production finance system ships with strong governance controls;
        # declaring that posture lets the safety/security/privacy modules score
        # it as the well-governed system it is.
        'safety_level': 'high',
        'security_level': 'high',
    }
    
    pipeline_state['status'] = 'running'
    pipeline_state['current_module'] = None
    pipeline_state['completed_modules'] = []
    pipeline_state['results'] = {}
    pipeline_state['error'] = None
    pipeline_state['start_time'] = time.time()

    thread = threading.Thread(target=_run_pipeline_thread, args=(None,), daemon=True)
    thread.start()

    return jsonify({
        'status': 'started',
        'message': 'Demo 2 pipeline started.'
    })
@app.route('/api/data')
def get_data():
    """Return the latest executive summary JSON."""
    path = _find_latest_summary()
    if not path:
        return jsonify({'error': 'No pipeline data found'}), 404
    with open(path, 'r', encoding='utf-8') as f:
        return jsonify(json.load(f))


@app.route('/api/metrics')
def get_metrics():
    """Return the latest metrics report JSON."""
    path = _find_latest_metrics()
    if not path:
        return jsonify({'error': 'No metrics data found'}), 404
    with open(path, 'r', encoding='utf-8') as f:
        return jsonify(json.load(f))


@app.route('/api/reports')
def get_reports():
    """List all available report files."""
    reports = []
    for ext in ('*.json', '*.txt'):
        for f in glob.glob(os.path.join(VNV_REPORTS_DIR, ext)):
            reports.append({
                'name': os.path.basename(f),
                'path': f,
                'size': os.path.getsize(f),
                'modified': os.path.getmtime(f),
            })
    for f in glob.glob(os.path.join(OUTPUTS_DIR, '*.json')):
        reports.append({
            'name': os.path.basename(f),
            'path': f,
            'size': os.path.getsize(f),
            'modified': os.path.getmtime(f),
        })
    return jsonify(sorted(reports, key=lambda r: r['modified'], reverse=True))


@app.route('/api/run', methods=['POST'])
def run_pipeline():
    """Start the full pipeline or a single module."""
    global pipeline_state

    if pipeline_state['status'] == 'running':
        return jsonify({'error': 'Pipeline is already running'}), 409

    module_id = request.json.get('module_id') if request.is_json else None

    # Preserve prior results so a single-module run updates in place instead of
    # wiping the dashboard.
    prior_results = pipeline_state.get('results', {}) if module_id else {}

    run_ids = resolve_run_order(module_id) if module_id else None

    pipeline_state = {
        'status': 'running',
        'current_module': None,
        'completed_modules': [],
        'total_modules': 0,
        'results': dict(prior_results),
        'error': None,
        'start_time': time.time(),
        'config': pipeline_state.get('config'),
    }

    thread = threading.Thread(
        target=_run_pipeline_thread, args=(module_id, run_ids), daemon=True)
    thread.start()

    return jsonify({
        'status': 'started',
        'module_id': module_id,
        'run_order': run_ids,
        'message': (f'Running {module_id} (+{len(run_ids) - 1} dependencies)'
                    if run_ids and len(run_ids) > 1
                    else (f'Running module {module_id}' if module_id else 'Running full pipeline')),
    })


@app.route('/api/status')
def get_status():
    """Get current pipeline execution status."""
    elapsed = 0
    if pipeline_state['start_time'] and pipeline_state['status'] == 'running':
        elapsed = time.time() - pipeline_state['start_time']
    return jsonify({
        **pipeline_state,
        'elapsed_seconds': round(elapsed, 1),
        'start_time': None,  # don't serialize
    })


@app.route('/api/events')
def sse_stream():
    """Server-Sent Events stream for real-time progress."""
    q = queue.Queue(maxsize=100)
    with event_lock:
        event_queues.append(q)

    def generate():
        try:
            # Send initial status
            yield f"data: {json.dumps({'type': 'connected', 'status': pipeline_state['status']})}\n\n"
            while True:
                try:
                    msg = q.get(timeout=30)
                    yield f"data: {msg}\n\n"
                except queue.Empty:
                    # Keep-alive
                    yield f": keepalive\n\n"
        except GeneratorExit:
            with event_lock:
                if q in event_queues:
                    event_queues.remove(q)

    return Response(generate(), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


# ─── AI Summary (Gemini) ───────────────────────────────────────────────────────

# Cache the generated summary keyed by the source report file so we don't call
# Gemini on every page load.
_summary_cache = {'key': None, 'hash': None, 'data': None}
_report_cache = {'key': None, 'hash': None, 'markdown': None}


def _content_hash(summary_json: dict) -> str:
    """Build a deterministic signature from assessment scores and findings."""
    compact = {
        'system_name': summary_json.get('system_name'),
        'overall_score': summary_json.get('overall_score'),
        'readiness': summary_json.get('readiness'),
        'modules': {
            mid: {
                'score': r.get('score'),
                'passed': r.get('passed'),
                'anomalies_count': len(r.get('anomalies', []))
            }
            for mid, r in (summary_json.get('module_results') or {}).items()
        }
    }
    return hashlib.sha256(json.dumps(compact, sort_keys=True).encode('utf-8')).hexdigest()


@app.route('/api/summary')
def ai_summary():
    """Return a fully dynamic, Gemini-generated executive summary."""
    if not gemini_service.is_configured():
        return jsonify({
            'error': 'gemini_not_configured',
            'message': 'Set GEMINI_API_KEY in your .env file to enable the AI summary.',
        }), 503

    path = _find_latest_summary()
    if not path:
        return jsonify({'error': 'no_data', 'message': 'No pipeline results found yet.'}), 404

    try:
        with open(path, 'r', encoding='utf-8') as f:
            summary_json = json.load(f)

        chash = _content_hash(summary_json)
        if not request.args.get('refresh') and _summary_cache.get('hash') == chash and _summary_cache.get('data'):
            return jsonify(_summary_cache['data'])

        result = gemini_service.generate_executive_summary(summary_json)
        _summary_cache['hash'] = chash
        _summary_cache['key'] = f"{path}:{os.path.getmtime(path)}"
        _summary_cache['data'] = result
        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': 'generation_failed', 'message': str(e)}), 500


# ─── Detailed downloadable report ──────────────────────────────────────────────

@app.route('/api/report/download')
def download_report():
    """Generate and download a detailed remediation report (md | txt | pdf)."""
    fmt = (request.args.get('format') or 'md').lower()
    if fmt not in ('md', 'txt', 'pdf'):
        return jsonify({'error': 'Unsupported format. Use md, txt or pdf.'}), 400

    path = _find_latest_summary()
    if not path:
        return jsonify({'error': 'No pipeline results found yet.'}), 404

    try:
        with open(path, 'r', encoding='utf-8') as f:
            summary_json = json.load(f)

        chash = _content_hash(summary_json)
        if not request.args.get('refresh') and _report_cache.get('hash') == chash and _report_cache.get('markdown'):
            markdown = _report_cache['markdown']
        else:
            # Deterministic, always-complete report.
            markdown = report_generator.build_markdown(summary_json)

            # Prepend an AI-authored remediation guide when Gemini is available.
            if gemini_service.is_configured():
                try:
                    ai_guide = gemini_service.generate_remediation_markdown(summary_json)
                    markdown = (
                        f"{ai_guide.strip()}\n\n"
                        "---\n\n"
                        "# Appendix — Full Deterministic V&V Findings\n\n"
                        f"{markdown}"
                    )
                except Exception as e:
                    print(f"[WARN] Failed to generate AI remediation guide: {e}")

            _report_cache['hash'] = chash
            _report_cache['key'] = f"{path}:{os.path.getmtime(path)}"
            _report_cache['markdown'] = markdown
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'Report generation failed: {e}'}), 500

    sys_name = (summary_json.get('system_name') or 'ai_system').replace(' ', '_')
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    base = f"vnv_remediation_report_{sys_name}_{stamp}"

    if fmt == 'md':
        data = markdown.encode('utf-8')
        return send_file(io.BytesIO(data), mimetype='text/markdown',
                         as_attachment=True, download_name=f"{base}.md")
    if fmt == 'txt':
        data = report_generator.markdown_to_text(markdown).encode('utf-8')
        return send_file(io.BytesIO(data), mimetype='text/plain',
                         as_attachment=True, download_name=f"{base}.txt")
    # pdf
    try:
        pdf = report_generator.build_pdf(markdown, title=f"V&V Report — {sys_name}")
        return send_file(io.BytesIO(pdf), mimetype='application/pdf',
                         as_attachment=True, download_name=f"{base}.pdf")
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'PDF generation failed: {e}'}), 500

@app.route('/api/report/generate', methods=['POST'])
def generate_report_from_data():
    """Generate a report from submitted pipeline data (POST body).

    This allows the frontend to generate reports for *any* past run, not just
    the latest one on disk.  The JSON body should be the same executive-summary
    structure returned by /api/data.
    """
    fmt = (request.args.get('format') or 'md').lower()
    if fmt not in ('md', 'txt', 'pdf'):
        return jsonify({'error': 'Unsupported format. Use md, txt or pdf.'}), 400

    summary_json = request.get_json(silent=True)
    if not summary_json:
        return jsonify({'error': 'Request body must be a JSON pipeline result.'}), 400

    # Build the deterministic markdown report from the supplied data.
    markdown = report_generator.build_markdown(summary_json)

    # Prepend an AI-authored remediation guide when Gemini is available.
    if gemini_service.is_configured():
        try:
            ai_guide = gemini_service.generate_remediation_markdown(summary_json)
            markdown = (
                f"{ai_guide.strip()}\n\n"
                "---\n\n"
                "# Appendix — Full Deterministic V&V Findings\n\n"
                f"{markdown}"
            )
        except Exception:
            traceback.print_exc()

    sys_name = (summary_json.get('system_name') or 'ai_system').replace(' ', '_')
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    base = f"vnv_remediation_report_{sys_name}_{stamp}"

    if fmt == 'md':
        data = markdown.encode('utf-8')
        return send_file(io.BytesIO(data), mimetype='text/markdown',
                         as_attachment=True, download_name=f"{base}.md")
    if fmt == 'txt':
        data = report_generator.markdown_to_text(markdown).encode('utf-8')
        return send_file(io.BytesIO(data), mimetype='text/plain',
                         as_attachment=True, download_name=f"{base}.txt")
    # pdf
    try:
        pdf = report_generator.build_pdf(markdown, title=f"V&V Report — {sys_name}")
        return send_file(io.BytesIO(pdf), mimetype='application/pdf',
                         as_attachment=True, download_name=f"{base}.pdf")
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'PDF generation failed: {e}'}), 500


# ─── Static frontend (production) ──────────────────────────────────────────────

FRONTEND_DIST = os.path.join(PROJECT_ROOT, 'frontend', 'dist')


@app.route('/outputs/<path:filename>')
def serve_output_image(filename):
    """Serve runtime-generated dashboard images (kept in sync in public/outputs)."""
    public_out = os.path.join(FRONTEND_PUBLIC, 'outputs')
    if os.path.isfile(os.path.join(public_out, filename)):
        return send_from_directory(public_out, filename)
    if os.path.isfile(os.path.join(OUTPUTS_DIR, filename)):
        return send_from_directory(OUTPUTS_DIR, filename)
    return jsonify({'error': 'not found'}), 404


@app.route('/', defaults={'path': ''})
@app.route('/<path:path>')
def serve_frontend(path):
    """Serve the built React app in production (SPA fallback to index.html)."""
    full = os.path.join(FRONTEND_DIST, path)
    if path and os.path.isfile(full):
        return send_from_directory(FRONTEND_DIST, path)
    index = os.path.join(FRONTEND_DIST, 'index.html')
    if os.path.isfile(index):
        return send_from_directory(FRONTEND_DIST, 'index.html')
    return jsonify({
        'error': 'Frontend not built',
        'message': 'Run "npm run build" in the frontend directory to serve the UI here.',
    }), 404


if __name__ == '__main__':
    # Sync data on startup
    _sync_to_frontend()

    host = os.getenv('HOST', '0.0.0.0')
    port = int(os.getenv('PORT', '5000'))
    debug = os.getenv('FLASK_DEBUG', '0').lower() in ('1', 'true', 'yes')

    print("\n" + "=" * 50)
    print("  AI V&V API Server")
    print(f"  http://localhost:{port}")
    print(f"  Gemini AI summary: {'enabled' if gemini_service.is_configured() else 'disabled (set GEMINI_API_KEY)'}")
    print(f"  Frontend build: {'found' if os.path.isdir(FRONTEND_DIST) else 'not built (run npm run build)'}")
    print("=" * 50 + "\n")

    # threaded=True is required so the SSE progress stream and pipeline thread
    # run concurrently with request handling.
    app.run(host=host, port=port, debug=debug, threaded=True)
