// Support board (admin side). Access is enforced by firestore.rules (isAdmin); this page only
// signs the admin in with Google and offers list / reply / status / delete.
import { initializeApp } from "https://www.gstatic.com/firebasejs/13.5.1/firebase-app.js";
import { initializeAppCheck, ReCaptchaV3Provider } from "https://www.gstatic.com/firebasejs/13.5.1/firebase-app-check.js";
import {
  getAuth, onAuthStateChanged, signInWithPopup, signOut, GoogleAuthProvider
} from "https://www.gstatic.com/firebasejs/13.5.1/firebase-auth.js";
import {
  getFirestore, collection, doc, writeBatch, serverTimestamp, query, where, orderBy, limit,
  onSnapshot, getDoc, getDocs, updateDoc
} from "https://www.gstatic.com/firebasejs/13.5.1/firebase-firestore.js";
import { firebaseConfig, APP_CHECK_SITE_KEY, ADMIN_UID, APPS } from "./config.js";

const STATUS = { open: "受付", in_progress: "対応中", resolved: "解決", closed: "終了" };
const TYPES = { bug: "不具合", request: "要望", question: "質問", report: "不適切なコンテンツ", other: "その他" };

const app = initializeApp(firebaseConfig);
if (APP_CHECK_SITE_KEY) {
  initializeAppCheck(app, { provider: new ReCaptchaV3Provider(APP_CHECK_SITE_KEY), isTokenAutoRefreshEnabled: true });
}
const auth = getAuth(app);
const db = getFirestore(app);

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
};
const fmt = (ts) => ts && ts.toDate ? ts.toDate().toLocaleString("ja-JP") : "";

let unsubList = null;
let unsubThread = null;
let currentId = null;

function renderAccount(user) {
  const box = $("account");
  box.replaceChildren();
  if (!user) {
    const b = el("button", "btn", "Google でログイン");
    b.onclick = () => signInWithPopup(auth, new GoogleAuthProvider()).catch((e) => alert(e.code || e.message));
    box.append(el("p", "note", "管理者の Google アカウントでログインしてください。"), b);
    return;
  }
  const isAdmin = user.uid === ADMIN_UID;
  box.append(el("p", "note", `ログイン中: ${user.email || "(no email)"}`));
  // Shown so the admin uid can be copied into config.js and firestore.rules during setup.
  box.append(el("p", "note", `UID: ${user.uid}`));
  if (!isAdmin) box.append(el("p", "error", "このアカウントは管理者として登録されていません（config.js と firestore.rules の UID を確認してください）。"));
  const b = el("button", "btn secondary", "ログアウト");
  b.onclick = () => signOut(auth);
  box.append(b);
}

function showList() {
  if (unsubThread) { unsubThread(); unsubThread = null; }
  $("view-thread").hidden = true;
  $("view-list").hidden = false;
  if (unsubList) unsubList();
  const f = $("filter").value;
  const base = collection(db, "threads");
  const q = f
    ? query(base, where("status", "==", f), orderBy("updatedAt", "desc"), limit(100))
    : query(base, orderBy("updatedAt", "desc"), limit(100));
  unsubList = onSnapshot(q, (snap) => {
    const list = $("thread-list");
    list.replaceChildren();
    if (snap.empty) { list.append(el("p", "note", "スレッドはありません。")); return; }
    snap.forEach((d) => {
      const t = d.data();
      const a = el("a", "thread-item");
      a.href = `#thread=${d.id}`;
      const head = el("div", "thread-head");
      head.append(el("span", `badge st-${t.status}`, STATUS[t.status] || t.status));
      head.append(el("span", "badge", TYPES[t.type] || t.type));
      if (t.lastBy === "user" && t.status !== "closed") head.append(el("span", "badge new", "要返信"));
      a.append(head, el("div", "thread-title", t.title),
        el("div", "note", `${APPS[t.app] || t.app} · ${fmt(t.updatedAt)} · ${t.lang || ""}`));
      list.append(a);
    });
  }, (err) => $("thread-list").replaceChildren(el("p", "error", `読み込みに失敗しました: ${err.code}`)));
}

function showThread(tid) {
  if (unsubList) { unsubList(); unsubList = null; }
  currentId = tid;
  $("view-list").hidden = true;
  $("view-thread").hidden = false;
  $("reply-status").textContent = "";
  $("messages").replaceChildren();
  getDoc(doc(db, "threads", tid)).then((s) => {
    if (!s.exists()) { $("thread-title").textContent = "スレッドが見つかりません"; return; }
    const t = s.data();
    $("thread-title").textContent = t.title;
    $("thread-meta").textContent = `${TYPES[t.type] || t.type} · ${APPS[t.app] || t.app}` +
      (t.appVersion ? ` · ${t.appVersion}` : "") + (t.device ? ` · ${t.device}` : "") +
      ` · 作成 ${fmt(t.createdAt)} · uid ${t.uid}`;
    $("status-select").value = t.status;
  });
  if (unsubThread) unsubThread();
  unsubThread = onSnapshot(query(collection(db, "threads", tid, "messages"), orderBy("createdAt", "asc")), (snap) => {
    const box = $("messages");
    box.replaceChildren();
    snap.forEach((d) => {
      const m = d.data();
      const item = el("div", `msg ${m.role === "admin" ? "from-admin" : "from-user"}`);
      item.append(el("div", "msg-head", `${m.role === "admin" ? "管理者" : "投稿者"} · ${fmt(m.createdAt)}`));
      item.append(el("div", "msg-body", m.body));
      box.append(item);
    });
  });
}

async function sendReply(ev) {
  ev.preventDefault();
  const body = $("reply-body").value.trim();
  if (!body || !currentId) return;
  $("reply-send").disabled = true;
  $("reply-status").textContent = "送信中…";
  try {
    const batch = writeBatch(db);
    batch.set(doc(collection(db, "threads", currentId, "messages")),
      { uid: auth.currentUser.uid, role: "admin", body, createdAt: serverTimestamp() });
    const st = $("status-select").value === "open" ? "in_progress" : $("status-select").value;
    batch.update(doc(db, "threads", currentId), { updatedAt: serverTimestamp(), lastBy: "admin", status: st });
    await batch.commit();
    $("status-select").value = st;
    $("reply-body").value = "";
    $("reply-status").textContent = "送信しました。";
  } catch (e) {
    $("reply-status").textContent = `送信に失敗しました: ${e.code || e.message}`;
  } finally {
    $("reply-send").disabled = false;
  }
}

async function saveStatus() {
  if (!currentId) return;
  try {
    await updateDoc(doc(db, "threads", currentId), { status: $("status-select").value });
    $("reply-status").textContent = "状態を保存しました。";
  } catch (e) {
    $("reply-status").textContent = `保存に失敗しました: ${e.code || e.message}`;
  }
}

async function deleteThread() {
  if (!currentId || !confirm("このスレッドとすべての返信を削除します。元に戻せません。よろしいですか？")) return;
  try {
    const msgs = await getDocs(collection(db, "threads", currentId, "messages"));
    const batch = writeBatch(db);
    msgs.forEach((d) => batch.delete(d.ref));
    batch.delete(doc(db, "threads", currentId));
    await batch.commit();
    location.hash = "";
  } catch (e) {
    alert(`削除に失敗しました: ${e.code || e.message}`);
  }
}

function route() {
  const m = location.hash.match(/^#thread=([A-Za-z0-9]+)$/);
  if (m) showThread(m[1]); else showList();
}

$("filter").addEventListener("change", showList);
$("reply-form").addEventListener("submit", sendReply);
$("status-save").addEventListener("click", saveStatus);
$("delete-thread").addEventListener("click", deleteThread);
window.addEventListener("hashchange", () => { if (auth.currentUser && auth.currentUser.uid === ADMIN_UID) route(); });

onAuthStateChanged(auth, (user) => {
  // An anonymous session left over from the poster page is not useful here.
  if (user && user.isAnonymous) { signOut(auth); return; }
  renderAccount(user);
  const ok = !!user && user.uid === ADMIN_UID;
  $("admin").hidden = !ok;
  if (ok) route();
});
