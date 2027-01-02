# Titi Upstream Check — 2027-01-02

Checked `T1ti/wowdecomp` branch `t1ti_main` `docs/` against the local snapshot at 2027-01-02T03:39Z.

| File | Upstream SHA-256 | Local `.secrets/from_Titi/` SHA-256 | Delta |
|---|---|---|---|
| `PM4.md` | `8A18B4E44943C5ED006C2FCE838998D9C0F6D8A449D427FE44A3CE4650E1B2D4` (249,186 B) | identical | **0** |
| `MakePathing.md` | `071630BC5C7C333F57980CD3FA46912ED90687D7EDFF1A17D9D1E38EE453701F` (16,213 B) | identical | **0** |
| `PM4-odd-cases.md` | `FCF9C029969BF3FFF496896EE9564EEF64C2D40F16F6C0692F1EB4C68DC3BED4` (25,887 B) | identical | **0** |

Latest upstream `docs/` commit: `ff5fb990` (2027-01-01T19:01:38Z) "WowEdit: the Pathing Tool names the floors and cells by what their flags mean", preceded by `1f66d9f6` (cell flag `0x20`, every byte accounted for), `5864aa31` (`SMPathRef`, MOGP 0x8000), `ee03b2d2` (`PATHCELL_FLAGS`, hole under deep liquid closed). All four are covered by [`titi-upstream-delta-2027-01-01.md`](titi-upstream-delta-2027-01-01.md) and [`titi-2027-01-01-alignment-receipt.md`](titi-2027-01-01-alignment-receipt.md), committed as `eee63066`.

**Result: up to date — no new upstream delta, no code or doc changes required.**
