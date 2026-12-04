---
name: credentials-lookup
description: How to get a missing token or login (Hugging Face, exchange, etc.) without asking the user first: Doppler, then surf
metadata:
  type: feedback
---

When a task needs a token or login that isn't on this PC, look for it in Doppler first, then use surf (the logged-in Chrome) to get it. Only then involve the user.

**Why:** On 2026-12-04 I asked the user to paste a Hugging Face token. They declined and said "check my doppler, if its not available then use surf".

**How to apply:**
1. Search every Doppler project and config for the key. Check names first. If the names don't help, check values by prefix (e.g. `hf_`) without printing them: `doppler secrets download --no-file --format json -p <p> -c <c>`. There are 9 projects (client-work, html, next, next-2, next-3, next-4, practice, school, projects).
2. Test a token's reach before using it. On 2026-12-04 all four `HUGGINGFACE_API_KEY` values (next-3/dev_jarvis-web, next-4/dev_managemental, next-4/dev_movieng-together, projects/dev_videos-edit2) were fine-grained inference-only tokens. They can't see `A5harib/paperbot-state` or write to the Space.
3. If Doppler has nothing that works, use surf. The `a5harib` profile is the right one for Hugging Face. If it's not signed in, run `surf handoff` so the user signs in in the small window. Then make a narrowly scoped token in the browser and store it in Doppler.

Related: [[gotchas]], [[paper-bots]]
