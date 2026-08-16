import React from 'react';

/**
 * GlassPanel component — encapsulates hardware-accelerated glass/acrylic surface
 * with cross-browser compatibility, fallback rendering, and clean props.
 */
export default function GlassPanel({
  children,
  className = '',
  style = {},
  as: Component = 'div',
  onClick,
  ...rest
}) {
  return (
    <Component
      className={`acrylic ${className}`.trim()}
      style={style}
      onClick={onClick}
      {...rest}
    >
      {children}
    </Component>
  );
}
