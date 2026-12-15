/**
 * FIELDNOTES — Workstation Interaction Script
 * 1. Accessible mobile horizontal navigation toggle.
 * 2. Interactive domain coordinate readout on the schematic TP53 track.
 */

(function () {
  "use strict";

  const toggle = document.querySelector("[data-nav-toggle]");
  const nav = document.querySelector("[data-topnav]");

  if (toggle && nav) {
    function setNavOpen(isOpen) {
      nav.classList.toggle("is-open", isOpen);
      toggle.setAttribute("aria-expanded", String(isOpen));
      toggle.textContent = isOpen ? "Close" : "Menu";
    }

    toggle.addEventListener("click", function () {
      const expanded = toggle.getAttribute("aria-expanded") === "true";
      setNavOpen(!expanded);
    });

    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && nav.classList.contains("is-open")) {
        setNavOpen(false);
        toggle.focus();
      }
    });
  }

  const domainButtons = document.querySelectorAll("[data-domain-btn]");
  const readoutInfo = document.querySelector("[data-schematic-info]");
  const readoutCoords = document.querySelector("[data-schematic-coords]");

  if (domainButtons.length && readoutInfo && readoutCoords) {
    function updateReadout(btn) {
      const title = btn.getAttribute("data-domain-title") || "";
      const coords = btn.getAttribute("data-domain-coords") || "";
      const note = btn.getAttribute("data-domain-note") || "";
      readoutInfo.textContent = title + (note ? " — " + note : "");
      readoutCoords.textContent = coords;
    }

    domainButtons.forEach(function (btn) {
      btn.addEventListener("click", function () {
        updateReadout(btn);
      });
      btn.addEventListener("keydown", function (event) {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          updateReadout(btn);
        }
      });
    });
  }
})();
