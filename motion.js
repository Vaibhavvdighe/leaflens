/* Native controls remain fully functional. Motion is restricted to the app's primary label. */
(() => {
  if (window.__plantMotionInstalled) return;
  window.__plantMotionInstalled = true;
  const fine = window.matchMedia('(pointer: fine) and (hover: hover) and (prefers-reduced-motion: no-preference)');
  const selector = '.st-key-analysis_actions button[data-testid="stBaseButton-primary"]';
  document.addEventListener('pointermove', (event) => {
    if (!fine.matches) return;
    const button = event.target.closest(selector);
    if (!button || button.disabled) return;
    const bounds = button.getBoundingClientRect();
    const x = Math.max(-4, Math.min(4, (event.clientX - bounds.left - bounds.width/2) * .045));
    const y = Math.max(-2, Math.min(2, (event.clientY - bounds.top - bounds.height/2) * .09));
    button.style.setProperty('--mag-x', `${x}px`);
    button.style.setProperty('--mag-y', `${y}px`);
  }, {passive: true});
  document.addEventListener('pointerout', (event) => {
    const button = event.target.closest(selector);
    if (button && !button.contains(event.relatedTarget)) {
      button.style.removeProperty('--mag-x');
      button.style.removeProperty('--mag-y');
    }
  }, {passive: true});
})();
