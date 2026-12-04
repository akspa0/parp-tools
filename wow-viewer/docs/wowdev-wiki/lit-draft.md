# LIT — Format Specification, `wowdev.wiki` Deltas & Rendering Pipeline

**Baseline `wowdev.wiki` Articles:**
- [LIT](https://wowdev.wiki/LIT)
- Successor DBC/DB2 tables: [DB/Light](https://wowdev.wiki/DB/Light) · [DB/LightParams](https://wowdev.wiki/DB/LightParams) · [DB/LightIntBand](https://wowdev.wiki/DB/LightIntBand) · [DB/LightFloatBand](https://wowdev.wiki/DB/LightFloatBand) · [DB/LightSkybox](https://wowdev.wiki/DB/LightSkybox)

**LIT** files store Alpha-era map lighting, fog, and sky color curves (`0.5.3` through `~0.11.x`) using a `2,880`-unit day/night clock (`24` real minutes per cycle) across weather and underwater conditions.

**Confidence labels** (per [wowdev-wiki/README.md](README.md)): **Verified** (backed by strict byte-exact decoding and corpus tests), **Working interpretation** (active rendering behavior supported by corpus data), **Open** (undecoded fields).

---

## 1. `wowdev.wiki` Assumptions vs. Modifications

| Aspect | `wowdev.wiki` Baseline Assumption ([LIT](https://wowdev.wiki/LIT)) | Empirically Verified / Codebase Modification |
|---|---|---|
| **Version `2` (`areatest.lit`)** | Undocumented; wiki starts at `0x80000003` (v8.3). | **Fully specified (`Verified`):** `version = 0x00000002`, `rawLightCount = -1`, `64`B light header (with reserved `0x1C` word instead of `dropoff`), `60`B legacy prefix (`15 × int32`), and **2** data sets (`9` tracks, `2` float bands, `0xA24`B each) = **`5,324` (`0x14CC`) bytes**. |
| **`lightCount == -1` rule** | Wiki notes `-1` yields a single partial entry. | `rawLightCount == -1` is valid for **all** versions (`v2`, `v83`, `v84`, `v85`; on `v83–v85` it reads `0` light headers and `1` `Partial` group); conversely, **`version == 2` is only valid when `rawLightCount == -1`**. |
| **Position axes & `1/36` scale** | Lists `(X, Y, Z)` and speculates `/36` is for *"Cube-Mapped LightMapping"*. | **Verified XZY fixed-point at `1/36` world units:** file layout is `(posX, posZ, posY)`, so game-world `XYZ = (rawX / 36, rawZ / 36, rawY / 36)`. `Radius`, `Dropoff`, and Float Band `0` (`FogEnd`) use the same `1/36` scale. |
| **4 light groups per light** | Calls groups `#1/#3` *"usually all black"* and `#2` *"might be ghost view"*. | Groups `0..3` are fixed weather/water states matching `DB/Light` Params: `0 = Clear`, `1 = Storm`, `2 = ClearWater`, `3 = StormWater`. |
| **Float band layout & `highlightSky`** | Calls the 7 float bands *"pretty difficult to interpret"*. | `Band 0 = FogEnd` (`1/36` units), `Band 1 = FogStartScalar`, followed by **`int32 highlightSky`**, then `Bands 2..5` (4 sky bands), then `int32 cloudMask`, then (v85 only) `4 × 10` parameter floats. |
| **Track `8` (`ShadowOpacity`)** | `CurrentLight` struct labels an extra field `ShadowOpacity`, while track `8` is `?`. | Kept strictly as **`Unknown8`** — not promoted to shadow opacity without client proof (`MCSH` terrain shadow bits are independent). |
| **Exact validation** | Wiki omits strict ordering/length checks. | All light headers precede all group payloads; total file length and per-group byte stride must match with zero trailing bytes. |

---

## 2. Binary File Structure (`Verified`)

### 2.1 File Header (`8` bytes)

| Offset | Type | Name | Description |
|---|---|---|---|
| `0x00` | `uint32` | `version` | Format version (`2`, `0x80000003`, `0x80000004`, `0x80000005`) |
| `0x04` | `int32` | `rawLightCount` | Light count (`>= 0`), or `-1` for single partial layout |

| Version | Hex | Era | Tracks/Group | Group Stride | Parameter Bands |
|---|---|---|---|---|---|
| `2` | `0x00000002` | Pre-alpha (`0.5.3`, `areatest.lit`) | `9` | `0xA24` (×2 data sets after `60`B prefix) | No |
| `83` | `0x80000003` | Alpha v8.3 | `14` | `0x1140` (`4,416`B; 4 groups = `0x4500`) | No |
| `84` | `0x80000004` | Alpha v8.4 (`0.5.3`) | `18` | `0x1550` (`5,456`B; 4 groups = `0x5540`) | No |
| `85` | `0x80000005` | Alpha v8.5 (`0.11.0+`) | `18` | `0x15F0` (`5,616`B; 4 groups = `0x57C0`) | Yes (`4 × 10` floats = `0xA0`B) |

### 2.2 Light Headers (`64` bytes × `headerCount`, contiguous before payloads)

| Offset | Type | Name | Description |
|---|---|---|---|
| `0x00` | `int32` | `chunkX` | ADT chunk X (`-1` = default/global light) |
| `0x04` | `int32` | `chunkY` | ADT chunk Y (`-1` = default/global light) |
| `0x08` | `int32` | `chunkRadius` | Chunk radius (`-1` = default/global light) |
| `0x0C` | `float` | `positionX` | Fixed-point world X (`÷ 36.0`) |
| `0x10` | `float` | `positionY` | Fixed-point world **Z** (height, `÷ 36.0`) |
| `0x14` | `float` | `positionZ` | Fixed-point world **Y** (`÷ 36.0`) |
| `0x18` | `float` | `radius` | Core radius (`÷ 36.0`) |
| `0x1C` | `float` | `dropoff` | Falloff distance (`÷ 36.0`; reserved/discarded in v2) |
| `0x20` | `char[32]` | `name` | Name string (`0x00` or `0xFD` terminated) |

A light is the **global/default light** when `rawLightCount == -1` or `(chunkX == -1 && chunkY == -1 && chunkRadius == -1)`.

### 2.3 Group Payload Structure

1. **Track Lengths:** `int32 trackLength[trackCount]` (`0..32` valid keyframes per track).
2. **Color Tracks (AoS interleaved slots, `256` bytes per track):**
   ```c
   struct LitColorKeyframeSlot {
     int32_t  timeOfDay;   // 0..2880 inclusive (2880 wraps to 0)
     uint32_t packedBgrx;  // Blue | (Green << 8) | (Red << 16) | (Unused << 24)
   };
   LitColorKeyframeSlot slots[32]; // only first trackLength[i] slots are active
   ```
3. **Float Bands & Group Flags (in exact disk order):**
   - *Standard v83–v85:*
     - `float fogEnd[32]` (Band `0`, `1/36` units)
     - `float fogStartScalar[32]` (Band `1`)
     - `int32 highlightSky` *(sits between Band 1 and Bands 2..5)*
     - `float skyBands[4][32]` (Bands `2..5`)
     - `int32 cloudMask`
     - *(v85 only)* `float parameterBands[4][10]` (`0xA0` bytes)
   - *Version 2 (`areatest.lit`, `0xA24`B per set):* `9` tracks + `float fogEnd[32]` + `float fogStartScalar[32]`, stored twice (`Partial` primary set + `LegacyPartialAlternate` set with alternate fog values `12000.0` / `0.5`).

### 2.4 Color Track Indices (`0..17`)

| Index | Semantic | Index | Semantic |
|---|---|---|---|
| `0` | `Direct` (directional sunlight) | `9` | `Sun` (v84/v85) |
| `1` | `Ambient` (ambient fill) | `10` | `SunHalo` (v84/v85) |
| `2` | `SkyTop` (zenith) | `11` | `Unknown11` |
| `3` | `SkyMiddle` | `12` | `Cloud` (v84/v85) |
| `4` | `SkyMiddleToHorizon` | `13` | `Unknown13` |
| `5` | `SkyAboveHorizon` | `14` | `Unknown14` |
| `6` | `SkyHorizon` (horizon) | `15` | `GroundShadow` (v84/v85) |
| `7` | `Fog` (fog / distant terrain) | `16` | `WaterLight` (shallow water, v84/v85) |
| `8` | `Unknown8` | `17` | `WaterDark` (deep water, v84/v85) |

---

## 3. Evaluating and Rendering LIT Data (`Working interpretation`)

### 3.1 World Clock & Cyclic Track Interpolation

- **Clock:** `2,880` units per day (`1,440` real seconds = `24` real minutes per cycle). Given normalized time $u \in [0, 1)$, wrapped time is $t = (u \bmod 1) \cdot 2880$.
- **Color decoding:** Unpack `BGRX` bytes to linear floats in $[0, 1]$: `R = ((p >> 16) & 0xFF) / 255`, `G = ((p >> 8) & 0xFF) / 255`, `B = (p & 0xFF) / 255`.
- **Cyclic linear interpolation:** Map time `2880` to `0`, sort active keyframes by `TimeOfDay`, and interpolate between adjacent keys `(t_a, c_a)` and `(t_b, c_b)`. Across midnight (`t < t_0` or `t > t_{N-1}`), wrap `(t_{N-1}, c_{N-1})` to `(t_0 + 2880, c_0)`.

### 3.2 Float Bands & Renderer Fog Range

- **Curve sampling:** Trim trailing near-zero (`< 0.0001`) entries from the 32-slot float band down to `populatedCount`. Step size is $\Delta t = 2880 / (\text{populatedCount} - 1)$; linearly interpolate `samples[floor(t / Δt)]` and `samples[ceil(t / Δt)]` (substituting the nonzero neighbor if one sample is `< 0.0001`).
- **World fog conversion:**
  $$\text{FogEnd} = \frac{\text{fogEndFixedUnits}}{36.0} \quad (\text{fallback } 1500.0\text{ yd if } \le 1\text{ or non-finite})$$
  $$\text{FogStart} = \operatorname{clamp}\big(\text{FogEnd} \cdot (1 - \operatorname{clamp}(\text{fogStartScalar}, 0, 1)),\; 0,\; \text{FogEnd} - 1\big)$$
  *(Default `fogStartScalar = 0.25` places fog start at `75%` of `FogEnd`.)*

### 3.3 Spatial Transform & Local-Zone Blending

1. **Coordinates:** Convert light center `(posX, posZ, posY) / 36.0` into renderer coordinates via `(MapOrigin - world.Y, MapOrigin - world.X, world.Z)` (`MapOrigin = 17066.66666`), and scale `Radius` and `Dropoff` by `1/36.0`.
2. **Spatial weight:** Evaluate the global/default light (Group `0` Clear) as the baseline. For each local light at distance $d$ from the camera:
   - Inside core (`d <= Radius` and `Radius > 0.01`): $w = 1.0$.
   - Inside falloff (`Dropoff > 0.01` and `d - Radius < max(1, Dropoff)`): $w = 1 - \frac{\max(0, d - \text{Radius})}{\max(1, \text{Dropoff})}$.
   - Blend sequentially over the accumulated baseline (`newW = clamp(totalW + w, 0, 1)`, `alpha = w / newW`, `accum = lerp(accum, localSample, alpha)`).

### 3.4 Sun Direction, Sky Dome & Scene Shader Consumption

- **Directional Sun Vector (`terrain → sun`):**
  - *Native Alpha `0.5.3.3368` trace:* piecewise-linear interpolation over 4 quarter-day polar angles `[127°, 110°, 127°, 110°]` at downward azimuth `225°`, negated to point toward the sun.
  - *Smooth solar arc:* constant `45°` azimuth with elevation cycling between `20°` (midnight) and `37°` (noon): $\text{el} = 20^\circ + 17^\circ \cdot \frac{\sin(2\pi u - \pi/2) + 1}{2}$.
- **Sky Dome:** Interpolate zenith (`SkyTop`) → mid sky bands (`3..5`) → `SkyHorizon`, blending toward `Fog` near the horizon (`vHeight < 0.15`), and overlay `Sun`/`SunHalo`/`Cloud` tracks when rendered.
- **Scene Shaders & Object Fog:**
  - **Terrain:** Standard Lambert `max(dot(N, L), 0)` weighted by baked `MCSH` shadow visibility (`1 - shadow * strength`) + `AmbientColor`, then linear distance fog `clamp((FogEnd - dist) / (FogEnd - FogStart), 0, 1)` toward `FogColor`.
  - **M2 / MDX & WMO:** Squared Half-Lambert `pow(dot(N, L) * 0.5 + 0.5, 2.0)` + `AmbientColor` (plus local point/WMO lights and baked `MOCV`), with delayed object fog `objectFogStart = min(FogEnd - 64, max(FogStart, FogEnd * 0.6))` (additive M2 blends attenuate toward black instead of mixing `FogColor`).
  - **WDL low-detail horizon:** Lambert + early distance haze (`smoothstep(FogStart * 0.45, FogEnd * 0.96, dist)` blended up to `0.92` toward `FogColor`).
- **DBC Fallback:** When `.lit` files are absent (`1.9+` clients), evaluate the exact same pipeline from build-scoped `Light` (`FalloffStart`/`FalloffEnd ÷ 36`), `LightParams`, `LightIntBand`, `LightFloatBand`, and `LightSkybox` DBC/DB2 tables.

---

## 4. Known Files & Discovery Order

| Map | File | Version | Notes |
|---|---|---|---|
| Azeroth | `areatest.lit` | `2` | Only known v2 partial file |
| Various | `lights.lit` / `light.lit` | `83–85` | Standard multi-light layout |

Search `World\<map>\` and `World\Maps\<map>\` in priority order (`lights.lit`, `areatest.lit`, `light.lit`, then alphabetical `.lit`).

---

## 5. Reference Implementation Notes (`wow-viewer`)

- **Core parser & models:** `wow-viewer/src/core/WowViewer.Core.IO/Lit/LitProfileReader.cs`, `LitProfileModels.cs`; tests in `wow-viewer/tests/WowViewer.Core.Tests/LitProfileReaderTests.cs`.
- **Spatial & time helpers:** `wow-viewer/src/core/WowViewer.Core/Lit/LitCoordinateTransform.cs`, `LitSourcePathResolver.cs`, `LitSpatialSampler.cs`, `Maps/WorldTimeCycle.cs`, `Terrain/TerrainLightingMath.cs`, `Terrain/TerrainSolarDirection.cs`, and `WowViewer.Core.Renderer/Terrain/Native0533368WorldLightDirection.cs`.
- **Build-scoped Light DBC fallback:** `wow-viewer/src/core/WowViewer.Core.IO/Lighting/BuildScopedLightDbcProfileResolver.cs`, `BuildScopedLightDbcModels.cs`, `LightDbcCatalog.cs`.
- **Runtime viewer shaders & current simplifications:** `wow-viewer/src/viewer/WoWViewer/Terrain/LitLoader.cs`, `TerrainLighting.cs`, `WorldScene.cs`, `TerrainRenderer.cs`, `WdlTerrainRenderer.cs`, `Rendering/SkyDomeRenderer.cs`, `Rendering/M2Renderer.cs`, `Rendering/WmoRenderer.cs`:
  - `WorldScene` currently calls `LitLoader.EvaluateLighting(..., includeUnprovenLocalZones: false)`, so local LIT zones are not blended in normal flight unless opted in.
  - `LitLoader` / `SkyDomeRenderer` currently evaluate and render only **5 color tracks** (`Direct`, `Ambient`, `SkyTop`, `SkyHorizon`, `Fog`) plus `FogEnd` and `FogStartScalar`; intermediate sky bands (`3–5`), `Sun`/`SunHalo` (`9–10`), `Cloud` (`12`), `GroundShadow` (`15`), `WaterLight`/`WaterDark` (`16–17`), and `SkyFloatBands` (`2..5`) are parsed but not yet wired into `SkyDomeRenderer` or `LiquidShader`.
