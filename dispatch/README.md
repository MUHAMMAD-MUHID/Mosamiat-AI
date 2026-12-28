# Mosamiat scheduler

Cloudflare calls the GitHub Actions workflow at minute 12 of every hour.
GitHub's native backup is due at minute 27 of every hour. Both triggers use one live worker
at a time and consult the same Hopsworks checkpoint. The backup checks the most
recent due slot even when GitHub starts it several hours late. A verified forecast
needs no further work. A missing forecast can be issued during its original hour.
After expiry, an unverified slot fails visibly and requires review.

Training runs every day at 01:37 UTC and shares the live worker to protect model promotion.

The Cloudflare trigger sends its intended UTC hour and expires at the next
hour. A late request cannot issue a forecast for the wrong hour. A prepared
forecast can still be replayed through the separate manual retry input.

Deploy after the workflow and its dispatch inputs are on `main`:

1. Sign in to the Cloudflare account with `npx wrangler login`.
2. Create a fine-grained GitHub token scoped to `MUHAMMAD-MUHID/Mosamiat-AI`
   with **Actions: Read and write** and an expiration. From `dispatch/`, set
   `GITHUB_DISPATCH_TOKEN` with `npx wrangler secret put GITHUB_DISPATCH_TOKEN`.
   Paste the token into Wrangler's prompt.
3. Run `npx wrangler deploy` from `dispatch/` and confirm the Cron Trigger
   `12 * * * *` in Cloudflare. The worker has no public HTTP route.
4. Check Workers Logs for `accepted`, then match its UTC hour with the
   GitHub run and its `verified 192 forecast rows` log. The corresponding backup
   should report `forecast already verified` for the same UTC hour.

The worker retries GitHub server errors twice within the hour. A transport
timeout is logged as an unknown result because GitHub may have accepted it.
Keep the GitHub backup enabled. To roll back the external trigger, remove the
Cloudflare Cron Trigger and revoke the token if it is no longer in use.

[Cloudflare Cron Triggers](https://developers.cloudflare.com/workers/configuration/cron-triggers/)
· [GitHub Actions dispatch permissions](https://docs.github.com/en/rest/actions/workflows#create-a-workflow-dispatch-event)
