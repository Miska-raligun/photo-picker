/// Keyboard-handler guards shared by the review page's shortcut handlers.

/// The key event is aimed at a text field, where letters are typing.
export function isTyping(e: KeyboardEvent): boolean {
  const t = e.target as HTMLElement | null;
  const tag = t?.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || !!t?.isContentEditable;
}

/// A modal dialog (viewer, settings, shortcuts…) is open over the page and
/// owns the keyboard.
export function modalOpen(): boolean {
  return !!document.querySelector('[role="dialog"][data-state="open"], [role="alertdialog"][data-state="open"]');
}

/// Number of columns a CSS grid currently lays out.
export function columnCount(grid: HTMLElement | null): number {
  if (!grid) return 1;
  return Math.max(1, getComputedStyle(grid).gridTemplateColumns.split(" ").filter(Boolean).length);
}
