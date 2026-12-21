// Support board email notifications.
// Writes documents to the "mail" collection, which the "Trigger Email from Firestore"
// extension (firebase/firestore-send-email) sends through your SMTP account.
//   - a poster writes in a thread  -> mail to the admin (ADMIN_EMAIL)
//   - the admin replies            -> mail to the poster, only if their account is linked to Google
import { initializeApp } from "firebase-admin/app";
import { getAuth } from "firebase-admin/auth";
import { getFirestore, FieldValue, Timestamp } from "firebase-admin/firestore";
import { onDocumentCreated } from "firebase-functions/v2/firestore";
import { onSchedule } from "firebase-functions/v2/scheduler";
import { defineString } from "firebase-functions/params";
import { logger } from "firebase-functions";

initializeApp();
const db = getFirestore();

// Set at deploy time (firebase deploy asks, or functions/.env).
const ADMIN_EMAIL = defineString("ADMIN_EMAIL", { description: "Address that receives new-post notifications" });
const SITE_URL = defineString("SITE_URL", { default: "https://micklab.web.app" });

const TYPES = {
  ja: { bug: "不具合", request: "要望", question: "質問", report: "不適切なコンテンツ", other: "その他" },
  en: { bug: "Bug", request: "Request", question: "Question", report: "Inappropriate content", other: "Other" }
};

const clip = (s, n) => (s.length > n ? s.slice(0, n) + "…" : s);

export const notifyOnMessage = onDocumentCreated(
  { document: "threads/{tid}/messages/{mid}", region: "asia-northeast1" },
  async (event) => {
    const msg = event.data && event.data.data();
    if (!msg) return;
    const { tid } = event.params;
    const tsnap = await db.doc(`threads/${tid}`).get();
    if (!tsnap.exists) return;
    const t = tsnap.data();
    const site = SITE_URL.value().replace(/\/+$/, "");

    if (msg.role === "user") {
      const to = ADMIN_EMAIL.value();
      if (!to) return;
      const first = event.params.mid === "first";
      await db.collection("mail").add({
        to,
        message: {
          subject: `[Mick Lab support] ${first ? "New thread" : "Reply"}: ${clip(t.title, 80)}`,
          text:
            `${first ? "New thread" : "New reply from the poster"}\n\n` +
            `Type: ${TYPES.en[t.type] || t.type}\nApp: ${t.app}\n` +
            (t.appVersion ? `Version: ${t.appVersion}\n` : "") +
            (t.device ? `Device: ${t.device}\n` : "") +
            `\n${clip(msg.body, 3000)}\n\n` +
            `Open: ${site}/support/admin.html#thread=${tid}\n`
        },
        createdAt: FieldValue.serverTimestamp()
      });
      return;
    }

    if (msg.role === "admin") {
      let email = null;
      try {
        const user = await getAuth().getUser(t.uid);
        const google = user.providerData.find((p) => p.providerId === "google.com");
        email = google ? google.email || user.email : null;
      } catch (e) {
        logger.warn("poster lookup failed", { tid, code: e.code });
        return;
      }
      if (!email) return;   // anonymous poster: no notification
      const en = t.lang === "en";
      const page = `${site}/${en ? "support-en.html" : "support.html"}#thread=${tid}`;
      await db.collection("mail").add({
        to: email,
        message: {
          subject: en
            ? `[Mick Lab] Reply to your thread: ${clip(t.title, 80)}`
            : `[Mick Lab] スレッドに返信がありました: ${clip(t.title, 80)}`,
          // The reply text itself is not included; the poster reads it on the signed-in page.
          text: en
            ? `The admin replied to your thread "${t.title}".\n\nOpen it here (sign in with the same Google account):\n${page}\n\n` +
              `This is an automatic notification. Please do not reply to this email.\n` +
              `If you no longer want these emails, please say so in the thread.\n`
            : `スレッド「${t.title}」に管理者から返信がありました。\n\n` +
              `次のページで確認してください（同じ Google アカウントでログインしてください）:\n${page}\n\n` +
              `このメールは自動送信です。このメールには返信しないでください。\n` +
              `通知が不要な場合は、スレッド内でお知らせください。\n`
        },
        createdAt: FieldValue.serverTimestamp()
      });
    }
  }
);

// Threads where the admin replied last and the poster has not answered for 14 days are
// treated as resolved and closed (the board's notes say so). Runs daily at 04:00 JST.
const AUTO_CLOSE_DAYS = 14;

export const autoCloseIdleThreads = onSchedule(
  { schedule: "0 4 * * *", timeZone: "Asia/Tokyo", region: "asia-northeast1" },
  async () => {
    const cutoff = Timestamp.fromMillis(Date.now() - AUTO_CLOSE_DAYS * 24 * 60 * 60 * 1000);
    const snap = await db.collection("threads")
      .where("lastBy", "==", "admin")
      .where("updatedAt", "<", cutoff)
      .get();
    const targets = snap.docs.filter((d) => d.data().status !== "closed");
    for (let i = 0; i < targets.length; i += 400) {
      const batch = db.batch();
      for (const d of targets.slice(i, i + 400)) {
        batch.update(d.ref, { status: "closed", closedBy: "auto", closedAt: FieldValue.serverTimestamp() });
      }
      await batch.commit();
    }
    logger.info("auto-closed idle threads", { count: targets.length, days: AUTO_CLOSE_DAYS });
  }
);
