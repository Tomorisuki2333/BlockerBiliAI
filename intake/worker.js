/**
 * Write-only intake for 「屏蔽鱼八股」 shared blocklist reports.
 *
 * Deploy this file yourself. Do not put GitHub tokens in the Android client.
 *
 * Required Worker secrets / vars:
 * - GITHUB_TOKEN: token that can write the private review repo only
 * - REVIEW_REPO: owner/private-review-repo
 * - REVIEW_BRANCH: usually main
 *
 * POST JSON:
 * { "action":"report", "reportId", "mid", "authorName", "sampleMessage", "installId", "createdAtMs" }
 * { "action":"withdraw", "reportId", "mid", "installId" }
 *
 * No GET endpoint lists the review queue.
 */

export default {
  async fetch(request, env) {
    if (request.method !== "POST") {
      return json({ ok: false, error: "method_not_allowed" }, 405);
    }
    if (!env.GITHUB_TOKEN || !env.REVIEW_REPO) {
      return json({ ok: false, error: "intake_not_configured" }, 500);
    }

    let body;
    try {
      body = await request.json();
    } catch (_err) {
      return json({ ok: false, error: "invalid_json" }, 400);
    }

    const action = String(body.action || "");
    if (action === "report") {
      return handleReport(body, env);
    }
    if (action === "withdraw") {
      return handleWithdraw(body, env);
    }
    return json({ ok: false, error: "unknown_action" }, 400);
  },
};

async function handleReport(body, env) {
  const mid = Number(body.mid || 0);
  const sample = String(body.sampleMessage || "").trim();
  const reportId = String(body.reportId || "").trim();
  if (!Number.isFinite(mid) || mid <= 0 || !sample || !reportId) {
    return json({ ok: false, error: "invalid_report" }, 400);
  }

  const record = {
    reportId,
    mid,
    authorName: String(body.authorName || "").slice(0, 64),
    sampleMessage: sample.slice(0, 300),
    installId: String(body.installId || "").slice(0, 80),
    createdAtMs: Number(body.createdAtMs || Date.now()),
    state: "pending",
  };
  const path = `pending/${reportId}.json`;
  const wrote = await putPrivateFile(env, path, JSON.stringify(record, null, 2), "add pending report");
  return wrote ? json({ ok: true }) : json({ ok: false, error: "write_failed" }, 502);
}

async function handleWithdraw(body, env) {
  const reportId = String(body.reportId || "").trim();
  const mid = Number(body.mid || 0);
  if (!reportId || !Number.isFinite(mid) || mid <= 0) {
    return json({ ok: false, error: "invalid_withdraw" }, 400);
  }
  const path = `pending/${reportId}.json`;
  const existing = await getPrivateFile(env, path);
  if (!existing) {
    return json({ ok: true, state: "missing" });
  }
  let record;
  try {
    record = JSON.parse(existing.content);
  } catch (_err) {
    return json({ ok: false, error: "corrupt_record" }, 500);
  }
  if (record.state && record.state !== "pending") {
    return json({ ok: true, state: record.state });
  }
  record.state = "withdrawn";
  record.withdrawnAtMs = Date.now();
  const wrote = await putPrivateFile(
    env,
    path,
    JSON.stringify(record, null, 2),
    "withdraw pending report",
    existing.sha
  );
  return wrote ? json({ ok: true, state: "withdrawn" }) : json({ ok: false, error: "write_failed" }, 502);
}

async function getPrivateFile(env, path) {
  const branch = env.REVIEW_BRANCH || "main";
  const url = `https://api.github.com/repos/${env.REVIEW_REPO}/contents/${path}?ref=${encodeURIComponent(branch)}`;
  const res = await fetch(url, { headers: githubHeaders(env) });
  if (res.status === 404) return null;
  if (!res.ok) return null;
  const data = await res.json();
  const content = data.content ? atob(String(data.content).replace(/\n/g, "")) : "";
  return { sha: data.sha, content };
}

async function putPrivateFile(env, path, text, message, sha) {
  const branch = env.REVIEW_BRANCH || "main";
  const url = `https://api.github.com/repos/${env.REVIEW_REPO}/contents/${path}`;
  const payload = {
    message,
    content: btoa(unescape(encodeURIComponent(text))),
    branch,
  };
  if (sha) payload.sha = sha;
  const res = await fetch(url, {
    method: "PUT",
    headers: githubHeaders(env),
    body: JSON.stringify(payload),
  });
  return res.ok;
}

function githubHeaders(env) {
  return {
    Authorization: `Bearer ${env.GITHUB_TOKEN}`,
    Accept: "application/vnd.github+json",
    "User-Agent": "blockerai-intake",
    "X-GitHub-Api-Version": "2022-11-28",
  };
}

function json(obj, status = 200) {
  return new Response(JSON.stringify(obj), {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8" },
  });
}
