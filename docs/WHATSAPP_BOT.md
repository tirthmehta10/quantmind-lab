# WhatsApp Market Bot

> The production component of [QuantMind Lab](../README.md). This page is its
> complete setup and operations guide. The research side of the project
> (models, datasets, experiments) is documented from the
> [project overview](../README.md).

Posts three US stock-market updates to **one** WhatsApp group, every trading
day, forever, from the cloud. No laptop, no server, no manual step.

| When (New York time) | What lands in the group |
| --- | --- |
| **8:00 am** | Pre-market brief — futures, overnight Asia & Europe, rates/FX/commodities, the day's catalysts, and a risk-on/risk-off read |
| **12:30 pm** | Midday pulse — live index levels, best & worst sectors, notable movers, VIX *(optional, easy to switch off)* |
| **4:15 pm** | Closing wrap — final numbers, sector winners & losers, biggest movers, volume, and a plain-English explanation of why it moved |

It can also run **live**: anyone in the group can @mention the bot and ask
things like "is NVDA a buy?" or "why is the market down?", and it replies
within a minute with live numbers, news and a clear buy / hold / avoid lean.
See [Live Q&A](#live-qa--ask-the-bot-in-the-group).

It skips weekends, US market holidays, and knows about half-days. It handles the
daylight-saving switch without drifting. If one data point fails it prints
"n/a" and sends the rest of the message anyway.

---

## What the messages look like

```
📊 *PRE-MARKET BRIEF*
_Tue 11 Aug · 8:00am ET_

*US FUTURES* _(vs prior close)_
🟢 S&P 500 +0.11% _(prev 7,753)_
🟢 Nasdaq +0.27% _(prev 26,605)_
⚪ Dow -0.00% _(prev 53,976)_

*OVERNIGHT*
🌏 🟢 Nikkei +2.08% · 🔴 Hang Seng -0.68%
🇪🇺 🔴 FTSE -0.35% · ⚪ DAX +0.02%

*RATES, FX & COMMODITIES*
🏛 US 10-yr 4.70% (+4bp)
🛢 Crude (WTI) 82.41 +0.34%
🥇 Gold 4,451 +2.04%
₿ Bitcoin $63,969 -1.35%
💵 Dollar (DXY) 99.81 -0.01%
😬 VIX 15.46 +3.76%

*TODAY'S CATALYSTS*
• 8:30a CPI (m/m) · cons. 0.2%, prev 0.3%
📈 Earnings: WMT (BMO) · CSCO (AMC)

🔴 *MOOD: RISK-OFF*
VIX up +3.8% to 15.5, a bid for gold; 10-yr yields higher at +4bp.
```

```
🔔 *CLOSING WRAP*
_Tue 11 Aug · 4:15pm ET_

*FINAL*
🔴 S&P 500 7,753 -0.06%
🔴 Nasdaq 26,605 -0.32%
🔴 Dow 53,976 -0.11%

*SECTOR WINNERS & LOSERS*
🟢 Energy +4.7% · Health Care +1.7% · Materials +0.6%
🔴 Real Estate -1.3% · Utilities -1.1% · Technology -0.9%

*BIGGEST MOVERS*
🟢 MPC +7.4% · PANW +5.8% · PSX +5.7%
🔴 ARM -5.2% · MRVL -4.6% · MO -4.1%

📊 Breadth 81↑ / 65↓ · Volume 0.79× the 20-day avg (light) · VIX 15.46 +3.76%

*WHY IT MOVED*
Stocks closed marginally lower across the board. Energy led (+4.66%) and
Real Estate lagged (-1.29%), with cyclicals clearly outpacing defensives.
```

---

## Security promises

These are enforced in code, not just documented — run `python test_guards.py`
to verify them yourself at any time.

1. **One destination, ever.** The only chat this bot can message is the group
   id in `ALLOWED_GROUP_ID`. Every send passes through an allowlist check;
   anything else aborts the run. It also refuses to start if that variable is
   missing or is not a group id (`@g.us`).
2. **Reads only what it must.** The scheduled posts call exactly one Green API
   endpoint, `sendMessage`. The live Q&A server also reads the bot account's
   incoming-message queue, but acts only on messages in your group that
   mention it; everything else is discarded unread. Nothing ever reads chat
   history (`readChat`, `getChatHistory`, `lastIncomingMessages`).
3. **No hard-coded credentials.** Token, instance id, API URL and chat id all
   come from environment variables / GitHub Secrets. `.env` is git-ignored.
4. **No secret in any log.** Green API puts your token *in the URL path*, so an
   ordinary crash would print it into your build log. Every log line and error
   string is passed through a redaction filter first.
5. **No bot signature.** Messages are sent exactly as composed — no "sent
   automatically", no footer, nothing appended.

**Run the bot from a PRIVATE repository** (step 7: your own private copy, not a
public fork) and store every credential as an encrypted GitHub Secret (step 8).
Do not commit `.env`. In the public QuantMind Lab repository the scheduled
workflow is switched off and holds no secrets; it runs only in a private copy
that you set up yourself.

---

## Setup — from zero

Total time: about 20 minutes. You need a computer with a terminal, a phone with
WhatsApp, and a GitHub account.

### 1. Get the code into a folder

```bash
mkdir -p ~/Developer/whatsapp-market-bot
cd ~/Developer/whatsapp-market-bot
# copy the project files here (or `git clone` your copy of it)
ls    # you should see main.py, requirements.txt, README.md, .github/ ...
```

### 2. Install Python and the dependencies

You need **Python 3.11 or newer**. Check with:

```bash
python3 --version
```

If that says 3.10 or lower, or "command not found", install from
[python.org/downloads](https://www.python.org/downloads/) and reopen your
terminal.

Then, from inside the project folder:

```bash
python3 -m venv .venv           # a private space for this project's packages
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The last command takes a minute or two. You are done when it prints
`Successfully installed ...`.

> From here on, every `python` command assumes that `source .venv/bin/activate`
> line has been run in your terminal. If you close the terminal, run it again.

### 3. Create a Green API instance

**Why Green API and not the official WhatsApp API?** Meta's WhatsApp Cloud API
and Twilio cannot post to WhatsApp *groups* — they are built for one-to-one
business messaging. Green API drives a linked WhatsApp session, which is the
only practical way to post into a normal friends group.

1. Go to **[console.green-api.com](https://console.green-api.com)** and register.
2. Click **Create an instance** and pick the free **Developer** plan.
   (Three messages a day is far inside its limits.)
3. Open your new instance. Write down these three values — you will need them
   in step 6:
   * **idInstance** — a number like `1101234567`
   * **apiTokenInstance** — a long string
   * **API URL** — either `https://api.green-api.com` or a per-instance host
     like `https://7105.api.greenapi.com`. Copy exactly what the page shows.

> Treat `apiTokenInstance` like a password. Anyone holding it can send messages
> as you.

### 4. Link your WhatsApp by scanning the QR code

1. On the instance page, click **Scan QR code**. A QR code appears.
2. On your phone, open **WhatsApp → Settings → Linked devices → Link a device**.
3. Point your phone at the QR code on screen.
4. Back in the console, refresh until the instance state reads **`authorized`**.
   That can take 10–30 seconds.

Notes:
* The bot posts *as you*, from your own number, into your own group. That is
  what makes it look like a normal message.
* Your phone can be offline for a while (WhatsApp allows roughly two weeks) but
  should come online periodically or the link expires and you re-scan.
* Do not log out of "Linked devices" — that unlinks the bot.

### 5. Find your group's chatId

The chat id looks like `120363000000000000@g.us`. Here is how to read it once,
by hand, from the Green API console:

1. In the console, open your instance and go to the **API** section.
2. Find the method **`getChats`** (under *Service methods*) and click
   **Execute** / **Send request**.
3. You get back a JSON list of your chats. Find the entry whose `"name"` is
   your friends group and copy its `"id"` — the value ending in `@g.us`.

If `getChats` returns an empty list, send any message in the group from your
phone first, wait a few seconds, and try again.

> This lookup is a one-time manual step *you* perform in Green API's own web
> console. The bot itself never calls `getChats` or any other read method — see
> the security promises above.

A personal chat id ends in `@c.us` instead. The bot deliberately **refuses** to
start if you put a `@c.us` id in `ALLOWED_GROUP_ID`, so you cannot accidentally
aim the group brief at one person.

### 6. Configure and test locally

```bash
cp .env.example .env
```

Open `.env` in any text editor and fill in the four required values from
steps 3 and 5:

```
GREEN_API_ID_INSTANCE=1101234567
GREEN_API_TOKEN=<your apiTokenInstance>
GREEN_API_URL=https://api.green-api.com
ALLOWED_GROUP_ID=120363000000000000@g.us
```

Now run the checks, in this order:

```bash
# a) Is everything configured? (never prints your secrets)
python main.py --check-config

# b) Do the security guards hold?
python test_guards.py

# c) Build all three messages and print them — sends NOTHING
python main.py --test
```

Step (c) is the important one: read the three messages in your terminal and
make sure you are happy with them. Nothing has been sent to WhatsApp yet.

When you are ready for a real one, send a single message to the group:

```bash
python main.py --test --mode premarket --send
```

Check your phone. If the message arrived, everything works.

> `--test` ignores the clock and the market calendar so you can try it at any
> time, on any day. Without `--send`, it never sends.

### 7. Create a PRIVATE GitHub repository

1. Go to [github.com/new](https://github.com/new).
2. Name it `whatsapp-market-bot`.
3. **Select "Private".** This matters: a public repo would expose your workflow
   run logs to the world.
4. Do **not** tick "Add a README" — you already have one.
5. Click **Create repository**, then push your folder:

```bash
git init
git add .
git commit -m "Market bot"
git branch -M main
git remote add origin https://github.com/<your-username>/whatsapp-market-bot.git
git push -u origin main
```

Before pushing, confirm your credentials are not going with it:

```bash
git status --short | grep -c "\.env$"    # must print 0
```

`.env` is listed in `.gitignore`, so it should never appear. If it does, stop
and remove it from the commit.

If you got the code with `git clone`, skip `git init`, `git add`, `git commit`
and `git remote add`, and point the clone at your private repository instead:
`git remote set-url origin https://github.com/<your-username>/whatsapp-market-bot.git`,
then `git push -u origin main`.

### 8. Add your credentials as encrypted GitHub Secrets

On GitHub: **your repo → Settings → Secrets and variables → Actions**.

On the **Secrets** tab, click *New repository secret* and add these four:

| Secret name | Value |
| --- | --- |
| `GREEN_API_ID_INSTANCE` | your idInstance |
| `GREEN_API_TOKEN` | your apiTokenInstance |
| `GREEN_API_URL` | your API URL |
| `ALLOWED_GROUP_ID` | your `...@g.us` group id |

Optional secrets:

| Secret name | Purpose |
| --- | --- |
| `ANTHROPIC_API_KEY` | Lets Claude write the closing "why it moved" paragraph. Without it, the bot uses its own built-in recap. |
| `ALERT_CHAT_ID` | Your personal `...@c.us` chat, for failure alerts. **Only takes effect if you also set the `ALLOW_ALERT_CHAT` variable to `true`** — see the note below. |

On the **Variables** tab (not secrets — these are not sensitive):

| Variable | Values | Default |
| --- | --- | --- |
| `ENABLE_MIDDAY` | `true` / `false` | `true` |
| `ANNOUNCE_HOLIDAYS` | `true` / `false` | `false` |
| `ALLOW_ALERT_CHAT` | `true` / `false` | `false` |
| `LOG_LEVEL` | `INFO` / `DEBUG` | `INFO` |

> **About `ALLOW_ALERT_CHAT`.** Leaving it unset keeps the bot strictly
> single-target: the group is the only chat it can reach, and failures show up
> in the GitHub Actions log only. Setting it to `true` *plus* setting
> `ALERT_CHAT_ID` is the one way to let it message a second chat — your own —
> so you hear about a breakage without checking GitHub. Your call; off is the
> stricter setting.

Secrets are encrypted at rest, are not readable once saved, and are masked in
build logs. The bot adds its own redaction on top.

### 9. Confirm the schedule works

1. Go to the **Actions** tab. If GitHub asks you to enable workflows, do it.
2. Select **WhatsApp Market Bot** in the left sidebar.
3. Click **Run workflow**, choose a mode, tick **dry_run**, and run it.
4. Open the run and read the log. A dry run builds the message and prints it
   without sending — you should see the full message text and no errors.
5. Repeat without **dry_run** ticked to send one real message.

After that, the scheduled runs take over. On the next trading day you should
see runs appear automatically around 8:00am, 12:30pm and 4:15pm New York time.

⚠️ **GitHub disables scheduled workflows in a repository with no activity for
60 days.** If the bot goes quiet after a couple of months, that is why: push any
commit, or open Actions and click *Enable workflow*. Setting a calendar reminder
to push a trivial commit every month or two avoids it entirely.

---

## Live Q&A — ask the bot in the group

The scheduled posts above can run for free on GitHub Actions. Answering
questions needs a program that is **always on**, so it runs on a small cloud
server instead (about $5/month on Railway), and that server can post the three
daily updates too, so you do not need GitHub Actions at all.

### How people ask

| In the group, type... | Example |
| --- | --- |
| @mention the bot | `@Market Bot should I buy AMD or NVDA?` |
| Reply to any bot message | *(swipe-reply)* `what about INTC?` |
| Start with `/ask` | `/ask how did tech do today?` |

Ordinary chat is ignored. Each answer uses live prices, trend, valuation,
analyst targets and earnings dates, plus a web search when news matters.
Buy/sell questions get the reasoning first, then one of 🟢 *Lean: Buy*,
🟡 *Lean: Hold / wait* or 🔴 *Lean: Avoid*, and the line
_Not financial advice. Do your own research._

### Use a separate WhatsApp number for the bot

So answers come from "Market Bot" rather than from you: install **WhatsApp
Business** on your phone, register it with a second number (a cheap prepaid
SIM or eSIM is more reliable than Google Voice, which WhatsApp often rejects),
add that number to the group, and link *that* account to Green API in step 4.

### Setup

1. **Get a Claude API key** at [console.anthropic.com](https://console.anthropic.com)
   and add a few dollars of credit. Put it in `.env` as `ANTHROPIC_API_KEY`.
2. **Try it in your terminal** (no WhatsApp needed):
   ```bash
   python live_bot.py --ask "is NVDA a buy right now?"
   ```
3. **Turn on incoming notifications in Green API.** In the console, open your
   instance → *Settings*: switch on receiving **incoming messages**, and
   leave the **webhook URL empty** (the bot collects notifications itself, so
   your server needs no public address).
4. **Check that mentions are recognised:**
   ```bash
   python live_bot.py --debug-mentions
   ```
   Then @mention the bot in the group. If the log says
   `counts as a question for the bot: no`, copy the number it shows after `@`
   into `.env` as `BOT_MENTION_IDS` and try again. (`/ask` and replies work
   either way.)
5. **Run it for real** locally once: `python live_bot.py`, ask a question in
   the group, and check the reply. Stop it with Ctrl+C.
6. **Deploy to Railway.** Push the code to your private GitHub repo (step 7),
   then at [railway.com](https://railway.com): *New Project → Deploy from
   GitHub repo* → pick the repo. Under the service's **Variables**, add
   `GREEN_API_ID_INSTANCE`, `GREEN_API_TOKEN`, `GREEN_API_URL`,
   `ALLOWED_GROUP_ID` and `ANTHROPIC_API_KEY`. Railway reads `railway.json`,
   runs `python live_bot.py`, and restarts it if it ever crashes.
   *Optional:* attach a Volume mounted at `/app/.state` so a redeploy never
   re-sends a daily update that already went out.
7. **Pick one place for the daily updates.** The server posts them by default
   (`ENABLE_SCHEDULED_POSTS=true`). If you do that, **skip GitHub Actions**
   (steps 8–9), or disable the workflow in the Actions tab. Running both sends
   every update twice.

### Costs and limits

* Railway: about $5/month for an always-on small service.
* Claude: an estimated 10–25 cents per answer (Claude Opus 5.5; the upper end
  when it searches the news). Limits keep this bounded:
  `QA_MAX_PER_PERSON_PER_HOUR` (default 5) and `QA_MAX_PER_DAY` (default 30),
  so the worst case is about $7 a day; a normal group asks far less. Check
  the usage page in the Anthropic console after the first few days. Set a monthly spend limit in the
  Anthropic console as a backstop.

### Honest caveats for the live bot

* Prices come from free sources and can lag ~15 minutes.
* The buy / hold / avoid lean is an opinion from public data. It does not know
  anyone's finances, and it can be wrong.
* Anything said in the group is sent to Claude to answer it only when someone
  addresses the bot; other messages are never sent anywhere.

---

## How the schedule survives daylight saving

GitHub's cron is UTC only, and New York is UTC-4 in summer but UTC-5 in winter.
A single UTC cron would drift by an hour twice a year.

The fix: every job is scheduled at **both** possible UTC times, and the script
checks the real New York clock and quietly exits unless it is inside a narrow
window. Exactly one of the two firings lands inside the window, all year round.

| Job | Target ET | Cron (UTC) |
| --- | --- | --- |
| Pre-market | 08:00 | `0 12,13 * * 1-5` |
| Midday | 12:30 | `30 16,17 * * 1-5` |
| Close | 16:15 | `15 20,21 * * 1-5` |
| Close (half-days) | 13:15 | `15 17,18 * * 1-5` |

So **about half of all scheduled runs will do nothing and exit successfully**.
That is by design — look for `outside the ... window` in the log. They are
green ticks, not failures, because a red cross a day would make real problems
invisible.

Half-days (the day after Thanksgiving, Christmas Eve, July 3rd) close at
1:00pm ET. The closing-wrap window is anchored to the *actual* closing bell
from the exchange calendar, so the wrap arrives at 1:15pm on those days.

---

## Command reference

```bash
python main.py --check-config              # validate setup, print no secrets
python main.py --test                      # build all three, print, send nothing
python main.py --test --mode close         # build just the closing wrap
python main.py --test --mode close --send  # ...and actually send it
python main.py --mode premarket            # a normal scheduled run
python main.py --mode close --force        # send now, ignoring window + dedupe
python main.py --mode close --dry-run      # everything except the send
python test_guards.py                      # security self-check
python live_bot.py                         # the always-on live Q&A server
python live_bot.py --ask "is AAPL a buy?"  # one answer in the terminal, no WhatsApp
python live_bot.py --check                 # validate live-bot configuration
python live_bot.py --debug-mentions        # see how @mentions arrive
```

Exit code `0` means sent **or** deliberately skipped. Exit `1` means a real
failure.

---

## Customising it

| I want to... | Do this |
| --- | --- |
| Turn off the midday message | Set the `ENABLE_MIDDAY` variable to `false` |
| Change the times | Edit `WINDOWS` in `config.py` **and** the matching crons in `.github/workflows/market-bot.yml` (remember: two crons per job) |
| Track different markets | Edit `INDEX_SPOT`, `ASIA`, `EUROPE`, `MACRO` in `config.py` — each entry is `("Label", ["TICKER"])` using Yahoo Finance symbols |
| Change which stocks count as "movers" | Edit `MOVERS_UNIVERSE` in `universe.py` |
| Reword the messages | Edit `messages.py` — one function per message |
| Change the risk-on/risk-off logic | Edit `market_mood()` in `analysis.py`; the scoring is commented |
| Pin known event dates (CPI, FOMC) | Create `econ_calendar.json`: `{"2026-08-12": ["8:30a CPI"]}` |

---

## Troubleshooting

**"Refusing to start — missing required environment variables"**
A secret is missing or misspelled on GitHub. Names are case-sensitive.

**"ALLOWED_GROUP_ID must be a GROUP id ending in '@g.us'"**
You used a personal chat id (`@c.us`). Redo step 5.

**"Green API returned HTTP 401 / 403"**
The token or instance id is wrong, or the instance is no longer authorized.
Open the Green API console and check the state says `authorized`; re-scan the
QR code if not.

**"Green API returned HTTP 466"**
You have hit the free plan's message quota, or the instance is not authorized.

**Messages stopped arriving**
Check in this order: (1) Actions tab — are runs happening? If not, the 60-day
inactivity rule has disabled the schedule. (2) Is the Green API instance still
`authorized`? (3) Open the most recent run's log.

**A value shows as `n/a`**
One ticker failed at both data sources. That is expected occasionally and is
exactly why it degrades to `n/a` instead of failing. If a value is `n/a` every
day, the symbol is probably wrong or delisted — check `config.py`.

**Runs show as skipped/green but nothing was sent**
Normal. Roughly half of scheduled runs are the "wrong" daylight-saving firing.
Look for `outside the ... window` in the log.

---

## Costs

* **GitHub Actions** — free. Private repos get 2,000 minutes/month; this uses
  roughly 60–90.
* **Green API** — the free Developer plan covers three messages a day.
* **Market data** — free (Yahoo Finance via `yfinance`, with Stooq as a
  fallback, and Nasdaq's public calendar).
* **Claude recap** — optional. About one cent a day at current Opus pricing.
  Leave `ANTHROPIC_API_KEY` unset and it costs nothing.

---

## A few honest caveats

* **Data is free, and priced accordingly.** `yfinance` is an unofficial scrape
  of Yahoo Finance. It is good enough for a friends group; it is not good
  enough to trade on. Prices can be delayed, and the midday numbers in
  particular are indicative rather than exact.
* **The scheduled "why it moved" paragraph is inferred from price action
  only.** Neither the built-in recap nor the optional Claude one has access to
  news (the live Q&A bot does, through web search). They
  describe what the data shows — rotation, breadth, volatility, rates — and are
  explicitly instructed not to invent a cause. Occasionally the real reason was
  a headline nobody in the pipeline can see.
* **This is not investment advice**, and nothing here is a recommendation.
* **Green API is a third party** driving a linked WhatsApp session. Automating
  your own account carries some risk of WhatsApp flagging it; three messages a
  day into one group is modest, but the risk is not zero.

---

## Research lab (not part of the bot)

`research/llm_lab/` is a separate workspace for building and training our own
language models. It has its own environment (`.venv-research`,
`requirements-research.txt`); the bot never imports it and never installs
its libraries. Start at the [project overview](../README.md) or the
[lab's README](../research/llm_lab/README.md).
