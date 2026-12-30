# Pricedesk

[![tests](https://github.com/egbertss/pricedesk/actions/workflows/tests.yml/badge.svg)](https://github.com/egbertss/pricedesk/actions/workflows/tests.yml)

What is a share's price doing, why did it jump, are insiders buying, and which kind of investor would like it? Pricedesk answers this on one interactive page per share. It uses free data and needs no API key.

Built by ([@egbertss](https://github.com/egbertss)). This is a personal project.

![The page for one share](docs/sample_page.png)

*An invented company, from `python price.py demo`.*

## What I found

I tested the usual trading rules on 20 large US stocks and the S&P 500 from 1990 to 2022, after costs.

- No rule earned more than holding the same shares. What the trend rules did was lower the worst fall. With the 50 and 200-day averages it went from 57% to 34% for the S&P 500.
- The five strongest of the twenty stocks, renewed monthly, earned 25% a year against 14% for the five weakest. All twenty companies survived until 2022, so the real gap is uncertain.
- Breakouts, dips, golden crosses and other setups were followed by about the same returns as any other month. The page still shows them, next to their own track record.

All tables are in [docs/rule_test.md](docs/rule_test.md).

## Try it

Python 3.9 or newer. The demo works without internet.

```bash
git clone https://github.com/egbertss/pricedesk.git
cd pricedesk
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python price.py demo
```

For real companies, tell the SEC who is asking (once), then look at a share:

```bash
python price.py email
python price.py look PLTR
```

| Command | What it does |
|---|---|
| `python price.py look PLTR` | The page for one share. Add `--funds` to include the hedge funds |
| `python price.py scan` | Ranks the watchlist, or `scan A,B,C` |
| `python price.py market` | Mood of the market in five questions, and the sectors |
| `python price.py insiders PLTR` | What directors, managers and 10% owners bought and sold |
| `python price.py track` | What is new since last time: insider trades, filings, trend changes |
| `python price.py funds PLTR` | Which of twelve well-known funds own it, and what changed |
| `python price.py fund citadel` | The largest positions of one fund |
| `python price.py watch PLTR,MSFT` | Prices every minute, with a note when a level breaks |
| `python price.py value MSFT` | DCF, peers and an Excel model with live formulas |
| `python price.py check` | Tries every function on live data and compares key figures with a second source |

## The investors

Each is a checklist of what they have said or written in public. The cut-offs are simplified so that free data can answer them. A pass means "fits the style". It does not mean the person or fund would buy it.

| Style | Looks for |
|---|---|
| Warren Buffett | High return on equity, steady profit, little debt, owner earnings above the bond yield |
| Benjamin Graham | Low P/E and P/B, strong current ratio, dividend |
| Peter Lynch | Growth that is not overpaid for (PEG), modest debt |
| Joel Greenblatt | High earnings yield and high return on capital |
| Short seller | Warning signs: profit without cash, slow-paying customers, new shares, rising debt |
| Mark Minervini | The eight points of his trend template |
| William O'Neil | Fast profit growth close to the year's high in a rising market |
| Turtle traders | A new 55-day high, out at a 20-day low |
| Citadel and other multi-manager funds | What is left of the share after taking the market out |
| Factor funds (AQR style) | Value, quality, momentum and low risk |

Citadel does not publish its models. The checklist only uses what is public: its equity books have to be [beta neutral](https://www.risk.net/node/7955800), with enough risk that is special to the shares themselves.

## How it works

| Part | How |
|---|---|
| Trend | Six yes or no questions on averages, twelve-month momentum and strength against the market |
| Setups | Nine patterns, each with what this share did in the month after earlier cases |
| Big moves | Days when the part the market does not explain passes three standard deviations, matched with earnings, analyst changes, SEC filings and headlines |
| Insiders | SEC Form 4, open-market trades only. Sales under a plan and sales to pay tax are shown apart |
| Red flags | Withdrawn accounts, late reports, listing warnings, auditor changes, new shares, months of cash left |
| Size and stop | The stop sits two average daily ranges below the price. The number of shares follows from the most you want to lose |
| Risk | One-day value at risk and expected shortfall at 95% and 99% from the last five years, next to a normal curve, with maximum drawdown, skewness and kurtosis. The 95% limit is checked against the days that followed |
| Trading rules | Decided at the close, earned from the next day, 0.1% cost per side, both halves of the period shown |
| Funds | Quarterly 13F reports at the SEC, matched by company name |
| Value | Mid-year DCF, dividend discount model, peers, and a WACC at market values |

Settings are in `strategy.toml`. Private ones go in `strategy.local.toml`, which Git ignores.

## Limits

- Yahoo data is unofficial and sometimes wrong. Prices can be 15 minutes late.
- Yahoo gives about four years of accounts. Buffett looks at ten or more.
- A 13F can appear 45 days after the quarter and leaves out shorts, cash and foreign shares. A hedge fund position can be half of a pair. A stock split shows up as a change in shares.
- Insiders sell for many reasons, so sales say little. [Cohen, Malloy and Pomorski (2012)](https://www.nber.org/papers/w16454) found that over half of insider trades are routine and predict nothing. This tool separates plans and tax, not habits.
- Most companies outside the US have no insider reports at the SEC, and Yahoo often has no accounts for them.
- The reason for a big move is matched by date. It is a lead, not proof.
- A stop does not protect against a jump overnight.
- The tests use companies that survived, and cash earns nothing in them.

## What is where

| Path | What it is |
|---|---|
| `price.py` | Commands and menu |
| `tape/` | Price signals, rules, investor styles, insiders, funds, market mood and the page |
| `desk/` | Data layer and valuation, shared with my stockdesk project |
| `research/rule_test.py` | Reproduces the tests above |
| `tests/` | Checks the arithmetic and that nothing looks ahead: `python -m pytest` |

## Data and terms

This repository holds code only. It contains no market data, no news and no company reports. The program fetches those on your own computer, and you are responsible for following each source's terms.

- **Yahoo Finance**, through [yfinance](https://github.com/ranaroussi/yfinance). For personal use. Do not republish the data or run it at high volume.
- **SEC EDGAR**. Public filings, free to use. The program stays under the SEC's limit of ten requests a second and sends your e-mail address with each request, as the SEC asks. The address is stored in `strategy.local.toml` only.
- **Google News**, off by default. Its terms allow personal, non-commercial use. Turn it on with `google_news = true` under `[moves]` in `strategy.local.toml`.

Pricedesk is not connected to or approved by Yahoo, Google, the SEC, or any investor, fund or company named here. Names are used only to say where an idea or a filing comes from.

**For education and research. This is not investment advice.** Nothing here is a recommendation to buy or sell.

## Credits

- Ideas for the price part come from [namuan/trading-utils](https://github.com/namuan/trading-utils) (MIT): the 20-day breakout with a rising average, RSI dips, relative strength, volatility-index signals and position size.
- The valuation methods draw on [anthropics/financial-services](https://github.com/anthropics/financial-services) (Apache 2.0), [himself65/finance-skills](https://github.com/himself65/finance-skills) (MIT) and [JoelLewis/finance_skills](https://github.com/JoelLewis/finance_skills) (MIT). The code here was written for this project.
- Rating spreads and the equity risk premium are from [Aswath Damodaran](https://pages.stern.nyu.edu/~adamodar/) at NYU Stern.
- Test prices come from [skfolio](https://github.com/skfolio/skfolio) (BSD-3-Clause). They are downloaded by the script and not included.

## Licence

[MIT](LICENSE)
