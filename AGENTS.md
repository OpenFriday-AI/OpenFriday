# AGENTS.md — Development Guidelines

## Mission
Build a delightful, responsive, and private desktop AI assistant that follows the user's design vision and delivers an exceptional user experience.

---

## 1. Follow User Design & Experience
- **User-Centric Design:** Prioritize the user's aesthetic preferences, UI layouts, and interaction flows.
- **Polished Feel:** Maintain smooth visual feedback, clean theming, and an intuitive, unobtrusive presence on the desktop.
- **Intentional Iteration:** Listen closely to user feedback and adapt implementations to match their intended look and behavior.

---

## 2. Engineering Best Practices
- **Smooth & Responsive UI:** Keep the main interface responsive. Always offload heavy operations (model inference, audio capture, long I/O) to background workers.
- **Clean & Readable Code:** Write modular, well-structured, and maintainable code with clear naming and sensible types.
- **Solid Architecture:** Keep UI, bridge/service layers, and inference engines decoupled so components can be tested and enhanced independently.
- **Safe Development:**
  - Avoid destructive filesystem or git operations.
  - Respect existing user settings and configurations.
  - Keep large binary weights and cache artifacts out of version control.
- **Reliable Verification:** Validate changes with quick builds, syntax checks, or tests to ensure a stable, regression-free assistant.
