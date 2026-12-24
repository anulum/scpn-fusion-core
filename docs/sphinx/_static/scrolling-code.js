// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Fusion Core — keyboard access to wide code blocks

// A code block that is wider than its column takes the keyboard focus, so the arrow keys can scroll it.
function focusWideBlocks() {
  for (const block of document.querySelectorAll("div.highlight pre")) {
    if (block.scrollWidth > block.clientWidth) {
      block.tabIndex = 0;
      block.setAttribute("role", "group");
      block.setAttribute("aria-label", "Code");
    } else {
      block.removeAttribute("tabindex");
      block.removeAttribute("role");
      block.removeAttribute("aria-label");
    }
  }
}

window.addEventListener("load", focusWideBlocks);
window.addEventListener("resize", focusWideBlocks);
