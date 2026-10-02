# Open Backlog — Separately Tracked Items

Items logged here are **open and unresolved**. They are deliberately out of
scope for the current work (Phase One diversification, Phase Two 15m pilot) and
must not be silently closed, bundled into an unrelated report, or assumed
resolved.

Last updated: 2026-08-23

---

## BACKLOG-1 — BTC/USDT Architecture C: `NEEDS_REVIEW`

**Status:** `NEEDS_REVIEW` (not validated, not quarantined)
**Symbol / timeframe:** `BTC/USDT`, `4h`
**Architecture:** `regime_chandelier` (arm C)
**Artifact:** `artifacts/wfo/btc_arch_c.json`

### Why it is open

The two independent leakage signals disagree, and project policy does not allow
the disagreement to be resolved in favour of the strategy:

- Ordinary WFO gate: `PASS`
- WFO-efficiency heuristic: **flagged** (`wfo_efficiency = 1.0743 > 1.0`
  ⇒ `LEAKAGE_SUSPECT`)
- Fixed-parameter `feature_shift=1` probe: **clean**
  (PF `1.3468 → 1.2079`, `NO_CLEAR_LEAKAGE`)
- Re-optimized probe: clean (`NO_CLEAR_LEAKAGE`)

Because the WFO-efficiency heuristic remains flagged, BTC-C is excluded from the
validated deployment set and from portfolio correlation analysis. It is *not*
quarantined, because unlike ETH-C its decisive fixed-parameter probe did hold.

### What closing it requires

A root-cause investigation with the same methodology and rigour as the ETH
Architecture C work. Use `reports/eth_arch_c_leakage_investigation.md` as the
template:

1. Causal audit of every arm-C-specific code path (chandelier exit accounting,
   trailing-stop update order, ATR delay handling) for future-bar access,
   centered rolling windows, negative shifts, and cross-fold regime cache reuse.
2. Determine whether `wfo_efficiency > 1` here is explained by
   **selection-on-the-test-set** rather than look-ahead. The mechanism is
   already documented in `engine/validation/leakage.py`
   ("Known confound: `wfo_efficiency > 1`"): `walk_forward_optimize` ranks its
   final pool by OOS expectancy, so the winner's OOS metric is a maximum over
   the shortlist and is optimistically biased by construction. Quantify with
   `selection_spread` (OOS expectancy distribution across the whole shortlist)
   and check whether efficiency stays above 1 *after* the shift — if it does,
   selection bias is the better explanation than leakage.
3. Reach one final verdict: `VALIDATED` or `QUARANTINED`. No third outcome.

**Hard constraint:** no gate threshold, leakage threshold, or shift sensitivity
may be changed to reach a verdict. Quarantine is an acceptable result.

### Evidence already on disk

- `reports/wfo_batch_summary_20260822_161902.json`
- `reports/shift_validation/shift_validation_BTC_USDT_4h.json`
- `reports/shift_validation_sweep_20260823_0345.md`
- `artifacts/wfo/btc_arch_c.json`

---

## BACKLOG-2 — TLS / Binance real-environment connectivity check

**Status:** unverified in a real network environment
**Scope:** the SSL-verification fix (mandatory CA bundle, no bypass path)

### Why it is open

The fix removed the `verify=False`-style bypass and now hands a verifying SSL
context (`CERT_REQUIRED`, hostname checking enabled) to both direct and
SOCKS5-proxied sessions, with the trusted bundle resolved from `TLS_CA_BUNDLE`
→ `SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE` → `certifi` → system defaults. A stale
`SOCKS5_SSL_VERIFY=false` is now a hard startup error.

All of that was validated **only** in the sandbox, where external DNS was
restricted. The static scan (`scripts/check_tls_verification.py`) and the unit
suite (`tests/test_tls_security.py`) prove the code contains no bypass; neither
proves that a real TLS handshake to Binance succeeds with verification fully
enabled — in particular through the local VPN/PacketTunnel SOCKS proxy whose
TLS-interception certificate was the original reason the bypass was introduced.

### What closing it requires

Before any VPS or live-adjacent deployment, in a real network environment:

1. A successful TLS handshake to Binance with verification fully enabled, both
   direct and through the SOCKS5 proxy path.
2. A successful **authenticated** REST call (signed private endpoint, e.g.
   account balance) — not just a public endpoint.
3. A successful authenticated **WebSocket** stream connection sustained long
   enough to confirm the handshake is not being silently downgraded or retried.
4. If the interception certificate is genuinely required, the resolution is an
   explicit `TLS_CA_BUNDLE` containing that CA — never re-disabling
   verification.

Record the outcome as its own report under `reports/`.

### Note on partial evidence gathered since

During Phase One candidate screening (2026-08-23) an unauthenticated HTTPS
`HEAD` against `data.binance.vision` succeeded with `certifi` verification
enabled from this machine. That is **not** closure of this item: it is a public
archive host, unauthenticated, not routed through the SOCKS5 proxy, and it
exercises neither the signed-REST nor the WebSocket path.

---

## Handling rules

- Neither item may be treated as "probably fine anyway."
- Neither item's strategy/config may enter a live or paper deployment set while
  its status is open.
- Closing either item requires its own report file under `reports/`, and an
  update to this file.
