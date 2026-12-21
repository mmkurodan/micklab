// Support board (poster side). Threads are private: Firestore rules let only the poster and the
// admin read them. Posters start anonymous and can link a Google account to keep access.
import { initializeApp } from "https://www.gstatic.com/firebasejs/13.5.1/firebase-app.js";
import { initializeAppCheck, ReCaptchaV3Provider } from "https://www.gstatic.com/firebasejs/13.5.1/firebase-app-check.js";
import {
  getAuth, onAuthStateChanged, signInAnonymously, linkWithPopup, signInWithCredential,
  signOut, GoogleAuthProvider
} from "https://www.gstatic.com/firebasejs/13.5.1/firebase-auth.js";
import {
  getFirestore, collection, doc, writeBatch, serverTimestamp, query, where, orderBy, limit,
  onSnapshot, getDoc
} from "https://www.gstatic.com/firebasejs/13.5.1/firebase-firestore.js";
import { firebaseConfig, APP_CHECK_SITE_KEY, APPS } from "./config.js";

const LANG = document.documentElement.lang === "en" ? "en" : "ja";
const T = {
  ja: {
    loading: "読み込み中…",
    anon: "ログインせずに利用中です。スレッドはこのブラウザからのみ見られます。返信のメール通知を受け取るには、Google アカウントと紐付けてください。",
    linked: (e) => `Google アカウント（${e}）と紐付け済みです。どの端末からでもスレッドを見られ、管理者の返信はこのアドレスにメールで通知されます。`,
    link: "Google アカウントと紐付ける",
    logout: "ログアウト",
    logoutConfirm: "ログアウトすると、別の Google アカウントでログインするまで、このブラウザではスレッドが見られなくなります。続けますか？",
    switchConfirm: "この Google アカウントは既に使われています。そのアカウントに切り替えますか？\n（このブラウザでログインせずに作ったスレッドは、切り替え後は見られなくなります）",
    linkFailed: "Google アカウントとの紐付けに失敗しました: ",
    myThreads: "自分のスレッド",
    none: "まだスレッドはありません。",
    newReply: "新しい返信",
    newThread: "新しいスレッドを作成",
    back: "← 一覧へ戻る",
    send: "送信",
    sending: "送信中…",
    sent: "送信しました。",
    reply: "返信を書く",
    closed: "このスレッドは終了しています。新しいスレッドを作成してください。",
    notFound: "スレッドが見つからないか、閲覧する権限がありません。",
    you: "あなた",
    admin: "管理者",
    needAgree: "注意事項への同意にチェックしてください。",
    needTitle: "件名と本文を入力してください。",
    denied: "送信できませんでした。前回の送信から 30 秒以上空けて、入力内容（文字数）を確認してから再度お試しください。",
    failed: "送信に失敗しました: ",
    status: { open: "受付", in_progress: "対応中", resolved: "解決", closed: "終了" },
    types: { bug: "不具合", request: "要望", question: "質問", report: "不適切なコンテンツ（AI の応答など）", other: "その他" }
  },
  en: {
    loading: "Loading…",
    anon: "You are using the board without signing in. Your threads can be viewed only from this browser. To get email notifications of replies, link a Google account.",
    linked: (e) => `Linked to your Google account (${e}). You can view your threads from any device, and replies from the admin are emailed to this address.`,
    link: "Link a Google account",
    logout: "Sign out",
    logoutConfirm: "After signing out, this browser cannot show your threads until you sign in with your Google account again. Continue?",
    switchConfirm: "This Google account is already in use. Switch to it?\n(Threads created in this browser without signing in will no longer be visible.)",
    linkFailed: "Could not link the Google account: ",
    myThreads: "My threads",
    none: "No threads yet.",
    newReply: "New reply",
    newThread: "Start a new thread",
    back: "← Back to the list",
    send: "Send",
    sending: "Sending…",
    sent: "Sent.",
    reply: "Write a reply",
    closed: "This thread is closed. Please start a new thread.",
    notFound: "The thread was not found, or you do not have permission to view it.",
    you: "You",
    admin: "Admin",
    needAgree: "Please confirm that you have read the notes.",
    needTitle: "Please enter a title and a message.",
    denied: "Could not send. Please wait at least 30 seconds after your previous post and check the length of your input, then try again.",
    failed: "Sending failed: ",
    status: { open: "Received", in_progress: "In progress", resolved: "Resolved", closed: "Closed" },
    types: { bug: "Bug", request: "Request", question: "Question", report: "Inappropriate content (AI responses, etc.)", other: "Other" }
  }
}[LANG];

const app = initializeApp(firebaseConfig);
if (APP_CHECK_SITE_KEY) {
  initializeAppCheck(app, { provider: new ReCaptchaV3Provider(APP_CHECK_SITE_KEY), isTokenAutoRefreshEnabled: true });
}
const auth = getAuth(app);
auth.languageCode = LANG;
const db = getFirestore(app);

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
};
const fmt = (ts) => ts && ts.toDate ? ts.toDate().toLocaleString(LANG === "ja" ? "ja-JP" : "en-US") : "";
const seenKey = (tid) => `support-seen-${tid}`;

let unsubList = null;
let unsubThread = null;
let currentThread = null;

// ---------- account ----------
function renderAccount(user) {
  const box = $("account");
  box.replaceChildren();
  const google = user.providerData.find((p) => p.providerId === "google.com");
  box.append(el("p", "note", google ? T.linked(google.email || "") : T.anon));
  const btn = el("button", "btn secondary", google ? T.logout : T.link);
  btn.onclick = google ? doLogout : doLink;
  box.append(btn);
}

async function doLink() {
  const provider = new GoogleAuthProvider();
  try {
    await linkWithPopup(auth.currentUser, provider);
    renderAccount(auth.currentUser);
  } catch (e) {
    if (e.code === "auth/credential-already-in-use") {
      const cred = GoogleAuthProvider.credentialFromError(e);
      if (cred && confirm(T.switchConfirm)) {
        await signInWithCredential(auth, cred);
      }
      return;
    }
    if (e.code !== "auth/popup-closed-by-user" && e.code !== "auth/cancelled-popup-request") {
      alert(T.linkFailed + (e.code || e.message));
    }
  }
}

async function doLogout() {
  if (!confirm(T.logoutConfirm)) return;
  await signOut(auth);   // onAuthStateChanged signs in anonymously again
}

// ---------- list ----------
function showList(uid) {
  if (unsubThread) { unsubThread(); unsubThread = null; }
  $("view-thread").hidden = true;
  $("view-list").hidden = false;
  if (unsubList) unsubList();
  const q = query(collection(db, "threads"), where("uid", "==", uid), orderBy("updatedAt", "desc"), limit(50));
  unsubList = onSnapshot(q, (snap) => {
    const list = $("thread-list");
    list.replaceChildren();
    if (snap.empty) { list.append(el("p", "note", T.none)); return; }
    snap.forEach((d) => {
      const t = d.data();
      const a = el("a", "thread-item");
      a.href = `#thread=${d.id}`;
      const head = el("div", "thread-head");
      head.append(el("span", `badge st-${t.status}`, T.status[t.status] || t.status));
      head.append(el("span", "badge", T.types[t.type] || t.type));
      const seen = Number(localStorage.getItem(seenKey(d.id)) || 0);
      const upd = t.updatedAt && t.updatedAt.toMillis ? t.updatedAt.toMillis() : 0;
      if (t.lastBy === "admin" && upd > seen) head.append(el("span", "badge new", T.newReply));
      a.append(head, el("div", "thread-title", t.title), el("div", "note", `${APPS[t.app] || t.app} · ${fmt(t.updatedAt)}`));
      list.append(a);
    });
  }, (err) => { $("thread-list").replaceChildren(el("p", "error", T.failed + err.code)); });
}

// ---------- thread ----------
function showThread(tid) {
  if (unsubList) { unsubList(); unsubList = null; }
  $("view-list").hidden = true;
  $("view-thread").hidden = false;
  $("thread-title").textContent = T.loading;
  $("thread-meta").textContent = "";
  $("messages").replaceChildren();
  $("reply-status").textContent = "";
  if (unsubThread) unsubThread();

  const tref = doc(db, "threads", tid);
  getDoc(tref).then((s) => {
    if (!s.exists()) { $("thread-title").textContent = T.notFound; $("reply-form").hidden = true; return; }
    currentThread = { id: tid, ...s.data() };
    const t = currentThread;
    $("thread-title").textContent = t.title;
    $("thread-meta").textContent = `${T.status[t.status] || t.status} · ${T.types[t.type] || t.type} · ${APPS[t.app] || t.app}` +
      (t.appVersion ? ` · ${t.appVersion}` : "") + (t.device ? ` · ${t.device}` : "");
    const closed = t.status === "closed";
    $("reply-form").hidden = closed;
    $("closed-note").hidden = !closed;
  }).catch(() => { $("thread-title").textContent = T.notFound; $("reply-form").hidden = true; });

  const mq = query(collection(db, "threads", tid, "messages"), orderBy("createdAt", "asc"));
  unsubThread = onSnapshot(mq, (snap) => {
    const box = $("messages");
    box.replaceChildren();
    snap.forEach((d) => {
      const m = d.data();
      const item = el("div", `msg ${m.role === "admin" ? "from-admin" : "from-user"}`);
      item.append(el("div", "msg-head", `${m.role === "admin" ? T.admin : T.you} · ${fmt(m.createdAt)}`));
      item.append(el("div", "msg-body", m.body));
      box.append(item);
    });
    localStorage.setItem(seenKey(tid), String(Date.now()));
  }, () => { $("thread-title").textContent = T.notFound; $("reply-form").hidden = true; });
}

function explain(err) {
  return err && err.code === "permission-denied" ? T.denied : T.failed + (err && (err.code || err.message));
}

async function sendReply(ev) {
  ev.preventDefault();
  const body = $("reply-body").value.trim();
  if (!body || !currentThread) return;
  const uid = auth.currentUser.uid;
  const btn = $("reply-send");
  btn.disabled = true; $("reply-status").textContent = T.sending;
  try {
    const batch = writeBatch(db);
    batch.set(doc(collection(db, "threads", currentThread.id, "messages")),
      { uid, role: "user", body, createdAt: serverTimestamp() });
    batch.update(doc(db, "threads", currentThread.id), { updatedAt: serverTimestamp(), lastBy: "user" });
    batch.set(doc(db, "users", uid), { lastPostAt: serverTimestamp() });
    await batch.commit();
    $("reply-body").value = "";
    $("reply-status").textContent = T.sent;
  } catch (e) {
    $("reply-status").textContent = explain(e);
  } finally {
    btn.disabled = false;
  }
}

// ---------- new thread ----------
async function createThread(ev) {
  ev.preventDefault();
  const f = ev.target;
  // form.title / form.body would hit HTMLFormElement properties, so go through elements.
  const g = (n) => f.elements.namedItem(n);
  const title = g("title").value.trim();
  const body = g("body").value.trim();
  if (!g("agree").checked) { $("new-status").textContent = T.needAgree; return; }
  if (!title || !body) { $("new-status").textContent = T.needTitle; return; }
  const uid = auth.currentUser.uid;
  const btn = $("new-send");
  btn.disabled = true; $("new-status").textContent = T.sending;
  try {
    const tref = doc(collection(db, "threads"));
    const batch = writeBatch(db);
    batch.set(tref, {
      uid, type: g("type").value, app: g("app").value, title,
      appVersion: g("appVersion").value.trim(), device: g("device").value.trim(),
      status: "open", createdAt: serverTimestamp(), updatedAt: serverTimestamp(), lastBy: "user", lang: LANG
    });
    batch.set(doc(db, "threads", tref.id, "messages", "first"),
      { uid, role: "user", body, createdAt: serverTimestamp() });
    batch.set(doc(db, "users", uid), { lastPostAt: serverTimestamp() });
    await batch.commit();
    f.reset();
    $("new-status").textContent = T.sent;
    location.hash = `#thread=${tref.id}`;
  } catch (e) {
    $("new-status").textContent = explain(e);
  } finally {
    btn.disabled = false;
  }
}

// ---------- boot ----------
function route() {
  const user = auth.currentUser;
  if (!user) return;
  const m = location.hash.match(/^#thread=([A-Za-z0-9]+)$/);
  if (m) showThread(m[1]); else showList(user.uid);
}

function fillSelectors() {
  const types = $("new-type");
  for (const [k, v] of Object.entries(T.types)) types.append(new Option(v, k));
  const apps = $("new-app");
  for (const [k, v] of Object.entries(APPS)) apps.append(new Option(v, k));
  prefillFromQuery();
}

// Deep link from an app: support.html?type=report&app=llama&title=..&body=..&appVersion=..&device=..
// (the LLM app's Report buttons). Only fills the new-thread form; nothing is sent until the user does.
function prefillFromQuery() {
  const q = new URLSearchParams(location.search);
  if (![...q.keys()].length) return;
  const f = $("new-form");
  const set = (name, max) => {
    const v = q.get(name);
    if (v) f.elements.namedItem(name).value = v.slice(0, max);
  };
  if (q.get("type") && T.types[q.get("type")]) $("new-type").value = q.get("type");
  if (q.get("app") && APPS[q.get("app")]) $("new-app").value = q.get("app");
  set("title", 100);
  set("body", 4000);
  set("appVersion", 60);
  set("device", 100);
  scrollToForm = Boolean(q.get("title") || q.get("body"));
}
let scrollToForm = false;

fillSelectors();
$("new-form").addEventListener("submit", createThread);
$("reply-form").addEventListener("submit", sendReply);
$("back-link").textContent = T.back;
window.addEventListener("hashchange", route);

onAuthStateChanged(auth, async (user) => {
  if (!user) {
    try { await signInAnonymously(auth); } catch (e) { $("account").textContent = T.failed + (e.code || e.message); }
    return;
  }
  renderAccount(user);
  $("board").hidden = false;
  route();
  if (scrollToForm) {
    scrollToForm = false;
    setTimeout(() => $("new-form").scrollIntoView({ behavior: "smooth", block: "start" }), 100);
  }
});
