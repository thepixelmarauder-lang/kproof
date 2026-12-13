# `kproof` Commercial & OEM Licensing

`kproof` is dual-licensed under the **GNU Affero General Public License v3.0 (`AGPL-3.0-only`)** and a **Commercial / OEM License**.

> **Free Internal Evaluation & Benchmarking (No Agreement Required):** Engineering teams, quant desks, and researchers may install, benchmark, audit, and prototype `kproof` internally at zero cost and with **zero telemetry or license keys**.
>
> **Free Community Commercial Tier (`$0/year` for `<= $100,000 USD`):** Solo developers, indie builders, and small organizations with **`$100,000 USD` or less** in annual gross revenue **and** `$100,000 USD` or less in total external funding/capital may ship closed-source commercial apps and proprietary SaaS powered by `kproof` for **$0** without AGPLv3 source disclosure (see exact eligibility below).

## When Is `kproof` Free?

### 1. Open Source & Evaluation (`AGPL-3.0-only`)

You do **not** need a paid commercial license if you are:

- Evaluating, benchmarking, auditing, or running internal proof-of-concept (PoC) tests locally or in private CI.
- Using `kproof` in academic research, education, or open-source projects licensed under **AGPL-3.0-only**.
- Deploying a service where the complete corresponding source code of your application is publicly released under **AGPL-3.0-only**.

### 2. Free Community Commercial Tier (`$0/year`, Closed-Source Permitted)

Under Option 2 (Commercial License), you are automatically granted a **$0/year Commercial License** to use `kproof` in closed-source products, internal commercial pipelines, or proprietary SaaS — with **no AGPLv3 source-disclosure obligation, no registration, no license keys, and zero telemetry** — provided **all** of the following conditions hold:

1. **Revenue, Funding & Budget Cap (`<= $100,000 USD`):** Your total annual gross revenue (not profit), annual operating budget, total external funding/investment/capital raised, and managed trading capital / assets under management (AUM) are **each `$100,000 USD` or less**, aggregated across all parent, subsidiary, and affiliated entities.
2. **Deploying / End-User Organization Qualifies:** If you are a contractor, consultant, or agency building software for a client, the **deploying / end-user organization** (not only the contractor) must independently meet the `$100,000 USD` cap.
3. **Own Applications, Games, Mods & Plugins Only (No OEM / Competing SDK Resale):** This tier covers shipping and operating your own application, SaaS, desktop tool, indie game, game mod, or audio plugin — including bundling `kproof` runtime libraries/wheels inside it — provided you are not repackaging or redistributing `kproof` (`kproof-verify`, `kproof-runtime`, `kproof-ffi`, or Python wheels) as a standalone or competing SDK, kernel engine, or OEM runtime.
4. **Friendly 60-Day Growth Grace Period:** If your organization exceeds the `$100,000 USD` cap, you have **60 calendar days** to transition smoothly to a paid Commercial Tier or switch to `AGPL-3.0-only` compliance — with zero retroactive penalties for compliant prior use.
5. **No Warranty / No SLA (`"AS IS"`):** The `$0` Community Commercial Tier is provided **"AS IS"**, without warranty of any kind, express or implied, and without indemnification, SLA, or liability (matching `AGPL-3.0-only` Sections 15–16). Paid tiers include commercial support and optional SLA/indemnification agreements.

## When Do You Need a Paid Commercial or OEM License?

You need a paid Commercial or OEM License if your deploying organization exceeds **`$100,000 USD`** in annual gross revenue or external funding (or requires OEM redistribution / SLA support) and you:

- Run `kproof` inside a **proprietary SaaS, API, cloud service, or multi-tenant platform** (including running untrusted or AI-generated user kernels via `compile_untrusted`) without open-sourcing your service under AGPLv3.
- Use `kproof` in **closed-source commercial applications** (quant finance, video/image/audio tools, databases, robotics, games, AI inference) without AGPLv3 copyleft obligations.
- **Embed or redistribute** `kproof` (`kproof-verify`, `kproof-runtime`, `kproof-ffi`, or Python wheels) inside a commercial SDK, hardware appliance, or OEM product (or inside a commercial desktop app / game / plugin whose deploying organization exceeds `$100,000 USD`).
- Require **commercial indemnification, formal audit deliverables, SLA support, or custom ISA / kernel engineering**.

## Commercial Tiers

> **Zero Telemetry & Air-Gapped Friendly:** Commercial `kproof` builds contain **no phone-home DRM, no license server callbacks, and no telemetry**. Compliance is governed cleanly by your commercial agreement so `kproof` runs identically in air-gapped quant, defense, industrial, and on-premise environments.

| Tier | Best For | Billing Options | Includes |
| :--- | :--- | :--- | :--- |
| **Community Commercial** | Solo devs & small orgs (**`<= $100K USD`** annual gross revenue & funding) | **$0 / Free** (self-serve, zero signup) | Closed-source product & SaaS commercial rights (no AGPLv3 source disclosure, no OEM resale), 60-day grace period on growth |
| **Indie / Startup** | Small teams (**`$100K – $1M`** annual revenue/funding, `< 10` engineers) | Monthly or Annual | Commercial rights for proprietary products & SaaS (no AGPLv3 source disclosure), standard issue tracker priority |
| **Pro / Team** | Production engineering teams, quant desks, SaaS platforms | Monthly or Annual | Organization-wide internal & SaaS deployment rights, priority bug & security fixes, kernel performance tuning guidance |
| **Enterprise / OEM** | Commercial redistribution, appliances, SDKs, regulated industries | Annual / Multi-Year | OEM redistribution rights, formal TCB audit package & compliance documentation, dedicated SLA, custom ISA/feature roadmap priority |

## How to License

To request a commercial quote, start a formal pilot evaluation agreement, or discuss OEM redistribution:

- **Email:** `thepixelmarauder@gmail.com`
- **GitHub:** <https://github.com/thepixelmarauder-lang/kproof>

Please include your organization name, approximate team/deployment scope, and whether you need SaaS/internal use or OEM redistribution.
