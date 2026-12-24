import { useLayoutEffect, useRef, type ReactNode } from 'react';

/** Shows its content above everything, including open dialogs. It never takes clicks or focus. */
export function TopLayer({ className = '', children }: { className?: string; children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);

  useLayoutEffect(() => {
    const element = ref.current;
    element?.showPopover?.();
    return () => element?.hidePopover?.();
  }, []);

  return (
    <div
      ref={ref}
      popover="manual"
      role="status"
      className={`pointer-events-none fixed h-auto w-auto items-center justify-center border-0 bg-transparent open:flex ${className}`}
    >
      {children}
    </div>
  );
}
