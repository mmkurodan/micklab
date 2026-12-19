// Support board settings. Fill these in from the Firebase console (see README "Support board").
// The web config is not a secret: access is enforced by firestore.rules and App Check.
export const firebaseConfig = {
  apiKey: "AIzaSyAJ1Z1RQd0_K11qTUMgVCdzzVnLFew2WwI",
  authDomain: "micklab.firebaseapp.com",
  projectId: "micklab",
  storageBucket: "micklab.firebasestorage.app",
  messagingSenderId: "730445951562",
  appId: "1:730445951562:web:aea8417605460ae5446cb3"
};

// Firebase Auth uid of the site admin (Google sign-in). Must match isAdmin() in firestore.rules.
export const ADMIN_UID = "QKdGntR42uadaHSzd1DY0Fbq7h93";

// reCAPTCHA v3 site key registered in App Check. Leave empty to run without App Check.
export const APP_CHECK_SITE_KEY = "";

// Apps offered in the "App" selector: value -> label.
export const APPS = {
  "llama": "LLM AI Server with llama.cpp",
  "llama-chat": "Dual AI Chat",
  "reversy": "Dual AI Reversy",
  "gguf": "GGUF Generator",
  "claritypdf": "OCR API Server (ClarityPDF)",
  "codegen": "Code Generator",
  "site": "Website / サイト",
  "other": "Other / その他"
};
