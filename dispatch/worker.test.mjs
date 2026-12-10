import assert from "node:assert/strict";
import test from "node:test";
import {dispatch} from "./worker.mjs";

const scheduled = Date.parse("2026-12-03T16:12Z");
const expiry = Date.parse("2026-12-03T17:00Z");

test("5xx retries use the same explicit scheduled hour", async () => {
  const requests = [], events = [], delays = [];
  const replies = [503, 502, 204];
  await dispatch(scheduled, {GITHUB_DISPATCH_TOKEN: "fixture"}, {
    request: async (url, options) => {
      requests.push(JSON.parse(options.body));
      return new Response(null, {status: replies.shift()});
    },
    now: () => scheduled,
    log: (e) => events.push(e),
    sleep: async (d) => { delays.push(d); },
  });
  assert.deepEqual(delays, [1000, 3000]);
  const expected = {
    ref: "main", inputs: {pipeline: "hourly", slot_id: "2026-12-03T16:00:00.000Z",
      expires_at: "2026-12-03T17:00:00.000Z"},
  };
  assert.deepEqual(requests, [expected, expected, expected]);
  assert.equal(events.at(-1).state, "accepted");
});

test("expired schedules and ambiguous transport avoid another request", async () => {
  let calls = 0;
  const request = async () => { calls++; throw new Error("private"); };
  const env = {GITHUB_DISPATCH_TOKEN: "fixture"};
  await dispatch(scheduled, env, {request, now: () => expiry, log: () => {}});
  assert.equal(calls, 0);
  await assert.rejects(
    dispatch(scheduled, env, {request, now: () => scheduled, log: () => {}}),
    /transport outcome unknown/,
  );
  assert.equal(calls, 1);
});
