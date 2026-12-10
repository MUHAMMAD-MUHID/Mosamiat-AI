const HOUR_MS = 60 * 60 * 1000;
const DELAYS_MS = [1000, 3000];
const REPO = "MUHAMMAD-MUHID/Mosamiat-AI";

export async function dispatch(scheduledTime, env, {
  request = fetch,
  now = Date.now,
  sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
  log = (entry) => console.log(JSON.stringify(entry)),
} = {}) {
  const start = Math.floor(scheduledTime / HOUR_MS) * HOUR_MS;
  const expiry = start + HOUR_MS;
  const slot_id = new Date(start).toISOString();
  const expires_at = new Date(expiry).toISOString();
  const event = (state, attempt, status) => log({
    state, slot_id, expires_at, scheduled_at: new Date(scheduledTime).toISOString(),
    observed_at: new Date(now()).toISOString(), attempt, status,
  });
  if (!env.GITHUB_DISPATCH_TOKEN) {
    event("missing_dispatch_token", 0);
    throw new Error("Missing GitHub dispatch credential");
  }

  for (let attempt = 1; attempt <= DELAYS_MS.length + 1; attempt++) {
    if (now() >= expiry) {
      event("expired", attempt);
      return;
    }
    event("attempt", attempt);
    let response;
    try {
      response = await request(
        `https://api.github.com/repos/${REPO}/actions/workflows/pipelines.yml/dispatches`,
        {
          method: "POST",
          headers: {
            Authorization: `Bearer ${env.GITHUB_DISPATCH_TOKEN}`,
            Accept: "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "Content-Type": "application/json",
            "User-Agent": "mosamiat-hourly-dispatch",
          },
          body: JSON.stringify({ref: "main", inputs: {pipeline: "hourly", slot_id, expires_at}}),
          signal: AbortSignal.timeout(Math.min(10000, expiry - now())),
        },
      );
    } catch {
      event("transport_outcome_unknown", attempt);
      throw new Error("Dispatch transport outcome unknown");
    }
    if (response.ok) {
      event("accepted", attempt, response.status);
      return;
    }
    event("rejected", attempt, response.status);
    if (response.status < 500 || attempt > DELAYS_MS.length) {
      throw new Error("GitHub rejected the hourly dispatch");
    }
    const delay = DELAYS_MS[attempt - 1];
    if (now() + delay >= expiry) {
      event("retry_would_expire", attempt);
      return;
    }
    await sleep(delay);
  }
}

export default {
  scheduled(controller, env, context) {
    context.waitUntil(dispatch(controller.scheduledTime, env));
  },
};
