/**
 * VeriCaP Project Website — Evaluation Data & Multi-View Video Manifest
 * ============================================================================
 * Covers three evaluation panels (50 layouts each):
 *   - Pos (Familiar):        47/50 (94.0%)
 *   - Task (Unseen):         47/50 (94.0%)
 *   - Cross-Benchmark:       45/50 (90.0%)
 *
 * All videos are self-contained H.264 (+faststart) 20 Hz clips inside assets/videos/.
 */

window.VERICAP_DATA = {
  meta: {
    brandPrefix: "Veri",
    brandAccent: "CaP",
    fullTitle: "VeriCaP — Verifiable Code as Policies for Reliable Robotic Manipulation",
    eyebrow: "VERIFIABLE ROBOTIC MANIPULATION",
    heroTitleHtml: "Turning Robot Programs into <em>Verifiable Policies</em> for Reliable Manipulation",
    heroDeck: "Author public code.  Verify every physical state.",
    authors: [
      { name: "Chongqing University", logo: "assets/images/cqu-logo.png" }
    ],
    affiliations: [],
    links: {
      paper: "", // Fill in arXiv or PDF URL when ready (e.g., "https://arxiv.org/abs/...")
      code: "https://github.com/Xuruiyi/VeriCaP",
      results: "#results",
      videos: "#demos",
      citation: "#citation"
    }
  },

  heroMedia: [
    {
      video: "assets/videos/task_mug_plate_ext.mp4",
      poster: "assets/thumbs/task_mug_plate.jpg",
      badge: "Unseen Task · 10/10",
      label: "Red mug onto yellow plate (preserving distractor mug)"
    },
    {
      video: "assets/videos/cross_handover_ext.mp4",
      poster: "assets/thumbs/cross_handover.jpg",
      badge: "Cross-Benchmark · 9/10",
      label: "Robosuite bimanual synchronized handover"
    }
  ],

  showcase: {
    eyebrow: "VERICAP IN ACTION",
    titleHtml: "See the <em>verification.</em>",
    collections: [
      {
        id: "pos",
        label: "Pos · Familiar",
        badge: "94%",
        summary: "Familiar LIBERO-Pro tasks under novel initial object positions (Portfolio B: 47/50 independent pass, 20 Hz frozen execution)."
      },
      {
        id: "task",
        label: "Task · Unseen",
        badge: "94%",
        summary: "Five newly composed unseen LIBERO tasks authored first-shot from a single public initial frame with zero target debugging (47/50 independent pass)."
      },
      {
        id: "cross",
        label: "Cross-Benchmark",
        badge: "90%",
        summary: "Transfer across five Robosuite manipulation tasks—including nut assembly, wiping, stacking, and bimanual handover (45/50 independent pass)."
      }
    ]
  },

  // All 15 real VeriCaP confirmation tasks with multi-view videos + thumbnails
  tasks: [
    /* ---------------- POS (FAMILIAR) · 47/50 = 94% ---------------- */
    {
      id: "pos_drawer_bowl",
      suite: "pos",
      suiteLabel: "Pos · Familiar",
      codeId: "libero_90-8",
      title: "Open top drawer & place bowl inside",
      shortTitle: "Drawer Bowl Placement",
      passRate: "10/10 (100%)",
      seed: "Key 101061",
      steps: "1,296 steps (64.8 s)",
      program: "paired_01 · contact tracking",
      summary: "Opens the top cabinet drawer, maintains ≥19.95 mm opening margin across all 10 novel layouts, and places the bowl stably inside.",
      thumb: "assets/thumbs/pos_drawer_bowl.jpg",
      cameras: [
        { name: "External View (agentview)", src: "assets/videos/pos_drawer_bowl_ext.mp4", tag: "20 Hz · Public RGB-D" },
        { name: "Wrist View (eye_in_hand)", src: "assets/videos/pos_drawer_bowl_wrist.mp4", tag: "20 Hz · Wrist Camera" }
      ]
    },
    {
      id: "pos_close_drawer",
      suite: "pos",
      suiteLabel: "Pos · Familiar",
      codeId: "libero_90-28",
      title: "Close the top drawer of the cabinet",
      shortTitle: "Close Top Drawer",
      passRate: "8/10 (80%)",
      seed: "Key 101161",
      steps: "287 steps (14.4 s)",
      program: "paired_00 · verified withdraw",
      summary: "Engages drawer handle via calibrated tool frame, pushes to closure, and executes verified clean withdrawal (10/10 with precision-close in contact study).",
      thumb: "assets/thumbs/pos_close_drawer.jpg",
      cameras: [
        { name: "External View (agentview)", src: "assets/videos/pos_close_drawer_ext.mp4", tag: "20 Hz · Public RGB-D" },
        { name: "Wrist View (eye_in_hand)", src: "assets/videos/pos_close_drawer_wrist.mp4", tag: "20 Hz · Wrist Camera" }
      ]
    },
    {
      id: "pos_pan_shelf",
      suite: "pos",
      suiteLabel: "Pos · Familiar",
      codeId: "libero_90-40",
      title: "Put the frying pan on the cabinet shelf",
      shortTitle: "Frying Pan on Shelf",
      passRate: "10/10 (100%)",
      seed: "Key 101266",
      steps: "433 steps (21.7 s)",
      program: "fixed36 · +36 mm lateral offset",
      summary: "Fixed +36 mm lateral clearance rescues both baseline insertion timeouts (180 ticks → 13 ticks) while preserving all 8 prior successes.",
      thumb: "assets/thumbs/pos_pan_shelf.jpg",
      cameras: [
        { name: "External View (agentview)", src: "assets/videos/pos_pan_shelf_ext.mp4", tag: "20 Hz · Rescued Key" },
        { name: "Wrist View (eye_in_hand)", src: "assets/videos/pos_pan_shelf_wrist.mp4", tag: "20 Hz · Wrist Camera" }
      ]
    },
    {
      id: "pos_nested_bowls",
      suite: "pos",
      suiteLabel: "Pos · Familiar",
      codeId: "libero_90-63",
      title: "Stack nested bowls and place on plate",
      shortTitle: "Nested Bowls to Plate",
      passRate: "9/10 (90%)",
      seed: "Key 101364",
      steps: "651 steps (32.6 s)",
      program: "nested_lift · lift-stage tracking",
      summary: "Lift-stage tracking halves median lateral drift from 15.24 mm to 7.42 mm, preserving continuous bowl-in-bowl protection during transfer.",
      thumb: "assets/thumbs/pos_nested_bowls.jpg",
      cameras: [
        { name: "External View (agentview)", src: "assets/videos/pos_nested_bowls_ext.mp4", tag: "20 Hz · Rescued Key" },
        { name: "Wrist View (eye_in_hand)", src: "assets/videos/pos_nested_bowls_wrist.mp4", tag: "20 Hz · Wrist Camera" }
      ]
    },
    {
      id: "pos_wine_cabinet",
      suite: "pos",
      suiteLabel: "Pos · Familiar",
      codeId: "libero_goal-2",
      title: "Put the wine bottle on top of the cabinet",
      shortTitle: "Wine Bottle on Cabinet",
      passRate: "10/10 (100%)",
      seed: "Key 101461",
      steps: "471 steps (23.6 s)",
      program: "frozen open draft · calibrated",
      summary: "Consistent side-approach bottle grasping and high-elevation placement on top of the cabinet across all 10 novel initial states.",
      thumb: "assets/thumbs/pos_wine_cabinet.jpg",
      cameras: [
        { name: "External View (agentview)", src: "assets/videos/pos_wine_cabinet_ext.mp4", tag: "20 Hz · Public RGB-D" },
        { name: "Wrist View (eye_in_hand)", src: "assets/videos/pos_wine_cabinet_wrist.mp4", tag: "20 Hz · Wrist Camera" }
      ]
    },

    /* ---------------- TASK (UNSEEN) · 47/50 = 94% ---------------- */
    {
      id: "task_ketchup_plate",
      suite: "task",
      suiteLabel: "Task · Unseen",
      codeId: "libero_novel-5",
      title: "Put ketchup bottle on plate (preserve soup can)",
      shortTitle: "Ketchup on Plate",
      passRate: "10/10 (100%)",
      seed: "Key 71541",
      steps: "411 steps (20.6 s)",
      program: "draft1 · first-shot open author",
      summary: "Authored first-shot from one public initial frame; grasps ketchup cleanly while satisfying the distractor soup-can protection obligation 10/10.",
      thumb: "assets/thumbs/task_ketchup_plate.jpg",
      cameras: [
        { name: "External View (agentview)", src: "assets/videos/task_ketchup_plate_ext.mp4", tag: "20 Hz · First-Shot" },
        { name: "Wrist View (eye_in_hand)", src: "assets/videos/task_ketchup_plate_wrist.mp4", tag: "20 Hz · Wrist Camera" }
      ]
    },
    {
      id: "task_pudding_cab",
      suite: "task",
      suiteLabel: "Task · Unseen",
      codeId: "libero_novel-6",
      title: "Put chocolate pudding on wooden cabinet",
      shortTitle: "Pudding on Cabinet",
      passRate: "9/10 (90%)",
      seed: "Key 71641",
      steps: "437 steps (21.9 s)",
      program: "draft1 · first-shot open author",
      summary: "Estimates dominant horizontal cabinet plane from public depth point clouds and places the chocolate pudding box stably on top.",
      thumb: "assets/thumbs/task_pudding_cab.jpg",
      cameras: [
        { name: "External View (agentview)", src: "assets/videos/task_pudding_cab_ext.mp4", tag: "20 Hz · First-Shot" },
        { name: "Wrist View (eye_in_hand)", src: "assets/videos/task_pudding_cab_wrist.mp4", tag: "20 Hz · Wrist Camera" }
      ]
    },
    {
      id: "task_mug_plate",
      suite: "task",
      suiteLabel: "Task · Unseen",
      codeId: "libero_novel-7",
      title: "Put red mug on yellow plate (preserve other mug)",
      shortTitle: "Red Mug on Plate",
      passRate: "10/10 (100%)",
      seed: "Key 71741",
      steps: "666 steps (33.3 s)",
      program: "draft1 · first-shot open author",
      summary: "Disambiguates the red mug from the adjacent yellow-white distractor mug using public RGB-D clusters and delivers 10/10 with zero collateral disturbance.",
      thumb: "assets/thumbs/task_mug_plate.jpg",
      cameras: [
        { name: "External View (agentview)", src: "assets/videos/task_mug_plate_ext.mp4", tag: "20 Hz · First-Shot" },
        { name: "Wrist View (eye_in_hand)", src: "assets/videos/task_mug_plate_wrist.mp4", tag: "20 Hz · Wrist Camera" }
      ]
    },
    {
      id: "task_mid_drawer",
      suite: "task",
      suiteLabel: "Task · Unseen",
      codeId: "libero_novel-8",
      title: "Close middle drawer of white cabinet (preserve ketchup)",
      shortTitle: "Close Middle Drawer",
      passRate: "10/10 (100%)",
      seed: "Key 71841",
      steps: "393 steps (19.7 s)",
      program: "draft1 · first-shot open author",
      summary: "Locates the middle drawer front via depth-plane slicing, closes smoothly, and avoids disturbing the nearby ketchup bottle across all 10 keys.",
      thumb: "assets/thumbs/task_mid_drawer.jpg",
      cameras: [
        { name: "External View (agentview)", src: "assets/videos/task_mid_drawer_ext.mp4", tag: "20 Hz · First-Shot" },
        { name: "Wrist View (eye_in_hand)", src: "assets/videos/task_mid_drawer_wrist.mp4", tag: "20 Hz · Wrist Camera" }
      ]
    },
    {
      id: "task_butter_milk",
      suite: "task",
      suiteLabel: "Task · Unseen",
      codeId: "libero_novel-9",
      title: "Put butter on plate & milk carton in tray",
      shortTitle: "Butter + Milk Dual-Goal",
      passRate: "8/10 (80%)",
      seed: "Key 71942",
      steps: "913 steps (45.7 s)",
      program: "draft1 · first-shot open author",
      summary: "Multi-stage composite unseen task requiring sequential verified support for both the butter box on the plate and milk carton in the tray.",
      thumb: "assets/thumbs/task_butter_milk.jpg",
      cameras: [
        { name: "External View (agentview)", src: "assets/videos/task_butter_milk_ext.mp4", tag: "20 Hz · First-Shot" },
        { name: "Wrist View (eye_in_hand)", src: "assets/videos/task_butter_milk_wrist.mp4", tag: "20 Hz · Wrist Camera" }
      ]
    },

    /* ---------------- CROSS-BENCHMARK (ROBOSUITE) · 45/50 = 90% ---------------- */
    {
      id: "cross_nut_asm",
      suite: "cross",
      suiteLabel: "Cross-Benchmark · Robosuite",
      codeId: "nut_assembly-0",
      title: "Square nut assembly onto target peg",
      shortTitle: "Nut Assembly Square",
      passRate: "8/10 (80%)",
      seed: "Key 72041",
      steps: "873 steps (43.7 s)",
      program: "parent · Robosuite transfer",
      summary: "Grasps the square nut handle from calibrated RGB-D geometry and aligns tightly over the vertical peg under strict release & stability checks.",
      thumb: "assets/thumbs/cross_nut_asm.jpg",
      cameras: [
        { name: "External View (agentview)", src: "assets/videos/cross_nut_asm_ext.mp4", tag: "20 Hz · Robosuite" },
        { name: "Wrist View (eye_in_hand)", src: "assets/videos/cross_nut_asm_wrist.mp4", tag: "20 Hz · Wrist Camera" }
      ]
    },
    {
      id: "cross_spill_wipe",
      suite: "cross",
      suiteLabel: "Cross-Benchmark · Robosuite",
      codeId: "spill_wipe-0",
      title: "Tabletop spill wiping with fixed wiper tool",
      shortTitle: "Tabletop Spill Wipe",
      passRate: "10/10 (100%)",
      seed: "Key 72141",
      steps: "962 steps (48.1 s)",
      program: "parent · fixed-wiper frame",
      summary: "Applies explicit fixed-wiper tool-frame calibration to sweep across randomized tabletop spill zones, passing 10/10 independent cleaning audits.",
      thumb: "assets/thumbs/cross_spill_wipe.jpg",
      cameras: [
        { name: "External View (agentview)", src: "assets/videos/cross_spill_wipe_ext.mp4", tag: "20 Hz · Robosuite" },
        { name: "Wrist View (eye_in_hand)", src: "assets/videos/cross_spill_wipe_wrist.mp4", tag: "20 Hz · Wrist Camera" }
      ]
    },
    {
      id: "cross_handover",
      suite: "cross",
      suiteLabel: "Cross-Benchmark · Robosuite",
      codeId: "two_arm_handover-0",
      title: "Two-arm synchronized hammer handover",
      shortTitle: "Two-Arm Handover",
      passRate: "9/10 (90%)",
      seed: "Key 72242",
      steps: "1,098 steps (54.9 s)",
      program: "parent · bimanual coordination",
      summary: "Coordinates two Panda arms to pick, align at a mutually reachable transfer pose, confirm receiving grasp closure, and cleanly release across 3 cameras.",
      thumb: "assets/thumbs/cross_handover.jpg",
      cameras: [
        { name: "External View (agentview)", src: "assets/videos/cross_handover_ext.mp4", tag: "20 Hz · Bimanual" },
        { name: "Arm 0 Wrist (robot0)", src: "assets/videos/cross_handover_wrist.mp4", tag: "20 Hz · Sender Wrist" },
        { name: "Arm 1 Wrist (robot1)", src: "assets/videos/cross_handover_wrist2.mp4", tag: "20 Hz · Receiver Wrist" }
      ]
    },
    {
      id: "cross_cube_stack",
      suite: "cross",
      suiteLabel: "Cross-Benchmark · Robosuite",
      codeId: "cube_stack-0",
      title: "Precision cube stacking on tabletop",
      shortTitle: "Cube Stacking",
      passRate: "8/10 (80%)",
      seed: "Key 72342",
      steps: "537 steps (26.9 s)",
      program: "parent · Robosuite transfer",
      summary: "Executes calibrated top-down pick and gentle vertical placement, verified via 10-tick post-release stability and undisturbed base-cube support.",
      thumb: "assets/thumbs/cross_cube_stack.jpg",
      cameras: [
        { name: "External View (agentview)", src: "assets/videos/cross_cube_stack_ext.mp4", tag: "20 Hz · Robosuite" },
        { name: "Wrist View (eye_in_hand)", src: "assets/videos/cross_cube_stack_wrist.mp4", tag: "20 Hz · Wrist Camera" }
      ]
    },
    {
      id: "cross_cube_restack",
      suite: "cross",
      suiteLabel: "Cross-Benchmark · Robosuite",
      codeId: "cube_restack-0",
      title: "Multi-stage cube restacking on new layouts",
      shortTitle: "Cube Restacking",
      passRate: "10/10 (100%)",
      seed: "Key 72441",
      steps: "749 steps (37.5 s)",
      program: "parent · Robosuite transfer",
      summary: "Transfers multi-step pick-and-stack verification cleanly to held-out Robosuite geometries, passing 10/10 independent physical replays.",
      thumb: "assets/thumbs/cross_cube_restack.jpg",
      cameras: [
        { name: "External View (agentview)", src: "assets/videos/cross_cube_restack_ext.mp4", tag: "20 Hz · Robosuite" },
        { name: "Wrist View (eye_in_hand)", src: "assets/videos/cross_cube_restack_wrist.mp4", tag: "20 Hz · Wrist Camera" }
      ]
    }
  ],

  /* ---------------- INTERACTIVE 4-TIER AUDIT SLIDER ---------------- */
  auditDemo: {
    title: "Watch how independent verification filters false positives.",
    note: "Counts from VeriCaP's 150-layout integrated confirmation run and 50-layout familiar-task paired study (Portfolio B). Native first-hit or stop-state checks miss mid-episode protection slips—independent replay catches every single one.",
    stages: [
      {
        pct: 25,
        label: "Tier 1 · Native First-Hit",
        cdef: "138 / 150 (92.0%)",
        dual: "48 / 50 (96.0%)",
        desc: "Checks if the simulator goal predicate turned true at least once anywhere during execution—even if the object later slipped or was knocked over."
      },
      {
        pct: 50,
        label: "Tier 2 · Terminal Stop State",
        cdef: "137 / 150 (91.3%)",
        dual: "48 / 50 (96.0%)",
        desc: "Requires the native goal predicate to remain satisfied at the final policy tick, filtering transient mid-trajectory touches."
      },
      {
        pct: 75,
        label: "Tier 3 · +10-Tick Settled Stability",
        cdef: "137 / 150 (91.3%)",
        dual: "48 / 50 (96.0%)",
        desc: "Replays exact issued controls in an isolated process and holds for 10 extra physics ticks to verify objects do not roll, bounce, or tip after release."
      },
      {
        pct: 100,
        label: "Tier 4 · Independent Physical Obligations",
        cdef: "134 / 150 (89.3%)",
        dual: "47 / 50 (94.0%)",
        desc: "Adds release, true physical support, clean withdrawal, and continuous protection (e.g., nested bowls never losing contact mid-flight or drawer remaining open)."
      }
    ]
  },

  /* ---------------- HEADLINE 3-PANEL STATS & LEADERBOARDS ---------------- */
  results: {
    headlineStats: [
      {
        value: "94",
        unit: "%",
        title: "Pos (Familiar)",
        desc: "47 / 50 independent pass across 5 familiar LIBERO-Pro tasks under novel object positions.",
        source: "5 familiar LIBERO-Pro tasks · 50 layouts"
      },
      {
        value: "94",
        unit: "%",
        title: "Task (Unseen)",
        desc: "47 / 50 independent pass via first-shot open authoring on 5 newly composed unseen tasks.",
        source: "5 unseen LIBERO tasks · 50 layouts"
      },
      {
        value: "90",
        unit: "%",
        title: "Cross-Benchmark",
        desc: "45 / 50 independent pass transferred to 5 Robosuite tasks including bimanual handover.",
        source: "5 Robosuite tasks · 50 layouts"
      }
    ],
    headlineNote:
      "Every score above is an independent replay-verified physical pass rate (checking stop state, +10-tick settled stability, release, support, and continuous protection) using strictly public RGB-D observations and zero in-episode LLM calls across 50 layouts per panel.",
    vsAspirePairs: [
      { label: "Pos (Familiar)", before: null, after: "94.0%" },
      { label: "Task (Unseen)", before: null, after: "94.0%" },
      { label: "Cross-Benchmark", before: null, after: "90.0%" }
    ],
    tables: {
      overall: {
        title: "Overall Three-Panel Independent Pass Rate (%)",
        scope: "50 layouts per panel · 150 total layouts · Independent physical replay verdict",
        defaultSort: "overall",
        protocol:
          "All rows report full-denominator independent replay pass rates across Pos (Familiar, 50 layouts), Task (Unseen, 50 layouts), and Cross-Benchmark (Robosuite, 50 layouts). VeriCaP (Ours) achieves 94.0% / 94.0% / 90.0% (92.7% overall, 139/150). Experimental numbers for LLM-LIBERO, RPent, ASPIRE, and OpenPI π₀.₅ are withheld here and will be populated upon final release.",
        columns: [
          { key: "method", label: "System", type: "text" },
          { key: "setting", label: "Details", type: "text" },
          { key: "pos", label: "Pos (Familiar)", type: "num" },
          { key: "task", label: "Task (Unseen)", type: "num" },
          { key: "cross", label: "Cross-Benchmark", type: "num" },
          { key: "overall", label: "Overall", type: "num" }
        ],
        rows: [
          { method: "VeriCaP (Ours)", setting: "Frozen RGB-D code · independent replay (20 Hz)", pos: 94.0, task: 94.0, cross: 90.0, overall: 92.7, isOurs: true },
          { method: "LLM-LIBERO", setting: "Bridge · OSC_POSE", pos: null, task: null, cross: null, overall: null },
          { method: "RPent", setting: "5-step replanning · OSC_POSE", pos: null, task: null, cross: null, overall: null },
          { method: "ASPIRE", setting: "Locked baseline · equal-budget CaP", pos: null, task: null, cross: null, overall: null },
          { method: "OpenPI π₀.₅", setting: "Direct VLA policy · OSC_POSE", pos: null, task: null, cross: null, overall: null }
        ]
      },
      pos: {
        title: "Pos (Familiar Tasks) — Per-Task Paired Breakdown (47 / 50 = 94.0%)",
        scope: "5 familiar LIBERO-Pro tasks × 10 novel layouts · Portfolio A vs Portfolio B",
        defaultSort: "armB",
        protocol:
          "Same 50 novel initial states evaluated identically across Portfolio A (44/50 = 88%, 32,521 steps) and Portfolio B (47/50 = 94%, 32,221 steps): 43 both-win, 4 B-only rescues, 1 B-only protection loss, 2 both-fail. In a follow-up precision-close study, Close Top Drawer further reached 10/10.",
        columns: [
          { key: "method", label: "Task", type: "text" },
          { key: "setting", label: "Portfolio B Mechanism", type: "text" },
          { key: "armA", label: "Portfolio A (%)", type: "num" },
          { key: "armB", label: "VeriCaP B (%)", type: "num" },
          { key: "rescues", label: "Net Rescue", type: "text" },
          { key: "stepsB", label: "Total Steps (10 keys)", type: "num", suffix: "" }
        ],
        rows: [
          { method: "libero_90-8 · Open drawer & bowl", setting: "Contact-stage tracking", armA: 100.0, armB: 100.0, rescues: "0 (margin 3.2→20.0 mm)", stepsB: 12938 },
          { method: "libero_90-40 · Pan on shelf", setting: "Fixed +36 mm lateral offset", armA: 80.0, armB: 100.0, rescues: "+2 rescues, 0 loss", stepsB: 4381 },
          { method: "libero_goal-2 · Wine on cabinet", setting: "Frozen open draft", armA: 100.0, armB: 100.0, rescues: "0 (10/10 held)", stepsB: 4951 },
          { method: "libero_90-63 · Nested bowls", setting: "Lift-stage tracking", armA: 80.0, armB: 90.0, rescues: "+2 rescues, -1 loss", stepsB: 6254 },
          { method: "libero_90-28 · Close top drawer", setting: "Baseline withdraw", armA: 80.0, armB: 80.0, rescues: "0 (10/10 in contact)", stepsB: 3697 }
        ]
      },
      task: {
        title: "Task (Unseen Combinations) — First-Shot Open Authoring (47 / 50 = 94.0%)",
        scope: "5 newly composed LIBERO BDDL tasks × 10 layouts · zero target debugging",
        defaultSort: "rate",
        protocol:
          "Each unseen task was authored once in an isolated context using only one public initial RGB-D frame, task language, and public CaP API signatures—with static lint pre-check and zero target-side rollouts prior to frozen confirmation.",
        columns: [
          { key: "method", label: "Unseen Task", type: "text" },
          { key: "setting", label: "Obligation / Constraint", type: "text" },
          { key: "passed", label: "Passed / 10", type: "text" },
          { key: "rate", label: "Independent (%)", type: "num" },
          { key: "protLoss", label: "Protection Loss", type: "num", suffix: "" }
        ],
        rows: [
          { method: "Novel-5 · Ketchup on plate", setting: "Preserve alphabet soup can", passed: "10 / 10", rate: 100.0, protLoss: 0 },
          { method: "Novel-7 · Red mug on yellow plate", setting: "Preserve yellow-white mug", passed: "10 / 10", rate: 100.0, protLoss: 0 },
          { method: "Novel-8 · Close middle drawer", setting: "Preserve ketchup bottle", passed: "10 / 10", rate: 100.0, protLoss: 0 },
          { method: "Novel-6 · Pudding on cabinet", setting: "Depth plane & placement", passed: "9 / 10", rate: 90.0, protLoss: 0 },
          { method: "Novel-9 · Butter + Milk dual-goal", setting: "Dual verified support", passed: "8 / 10", rate: 80.0, protLoss: 0 }
        ]
      },
      cross: {
        title: "Cross-Benchmark (Robosuite) — Multi-Task Transfer (45 / 50 = 90.0%)",
        scope: "5 Robosuite tasks × 10 held-out layouts · single-arm & bimanual",
        defaultSort: "rate",
        protocol:
          "Evaluates frozen VeriCaP programs across five distinct Robosuite manipulation tasks with calibrated tool frames (parallel gripper & fixed wiper) and dual-arm synchronization, independently replayed over 41,420 control steps.",
        columns: [
          { key: "method", label: "Robosuite Task", type: "text" },
          { key: "setting", label: "Embodiment / Tool", type: "text" },
          { key: "passed", label: "Passed / 10", type: "text" },
          { key: "rate", label: "Independent (%)", type: "num" },
          { key: "protLoss", label: "Protection Loss", type: "num", suffix: "" }
        ],
        rows: [
          { method: "spill_wipe-0 · Spill Wiping", setting: "Single-arm fixed wiper", passed: "10 / 10", rate: 100.0, protLoss: 0 },
          { method: "cube_restack-0 · Cube Restack", setting: "Single-arm parallel gripper", passed: "10 / 10", rate: 100.0, protLoss: 0 },
          { method: "two_arm_handover-0 · Handover", setting: "Bimanual synchronized", passed: "9 / 10", rate: 90.0, protLoss: 0 },
          { method: "nut_assembly-0 · Square Nut", setting: "Precision peg insertion", passed: "8 / 10", rate: 80.0, protLoss: 0 },
          { method: "cube_stack-0 · Cube Stack", setting: "Single-arm stacking", passed: "8 / 10", rate: 80.0, protLoss: 1 }
        ]
      }
    }
  },

  /* ---------------- PAIRED SAME-SEED RESCUE DIAGNOSTICS ---------------- */
  pairedRescues: [
    {
      id: "pan_rescue",
      tab: "Pan on Shelf · Key 101266",
      eyebrow: "PAIRED SAME-SEED RESCUE · LIBERO_90-40",
      title: "From 180-tick insertion timeout to clean 13-tick placement.",
      description:
        "On identical initial state Key 101266, the baseline policy (Portfolio A) stalls at the cabinet shelf opening with a 0.0355 rad joint residual until exhausting its 180-tick insertion cap. Applying the verified +36 mm lateral clearance offset (Portfolio B) clears the shelf lip cleanly, drops tick-12 residual to 0.0164 rad, and raises Pan-on-Shelf to 10/10 with zero regressions.",
      baselineVideo: "assets/videos/pos_pan_shelf_base_ext.mp4",
      baselinePoster: "assets/thumbs/pos_pan_shelf_base.jpg",
      baselineLabel: "Baseline (Portfolio A) · Timeout FAIL",
      oursVideo: "assets/videos/pos_pan_shelf_ext.mp4",
      oursPoster: "assets/thumbs/pos_pan_shelf.jpg",
      oursLabel: "VeriCaP (Portfolio B) · Verified PASS",
      metrics: [
        { k: "Insertion Ticks", v: "180 → 13 ticks" },
        { k: "Tick-12 Residual", v: "0.0355 → 0.0164 rad" },
        { k: "First Control Fork", v: "Tick 234 (verified)" },
        { k: "Task Panel Score", v: "8/10 → 10/10" }
      ]
    },
    {
      id: "bowl_rescue",
      tab: "Nested Bowls · Key 101364",
      eyebrow: "PAIRED SAME-SEED RESCUE · LIBERO_90-63",
      title: "Halving lift drift to preserve continuous protection.",
      description:
        "On Key 101364, the baseline policy passes the native terminal goal check—yet independent physics replay reveals the stacked bowls lost contact at tick 586 during descent (15.90 mm lift drift). VeriCaP's lift-stage tracking cuts drift in half to 7.58 mm (median 15.24 → 7.42 mm across all 10 keys), keeping continuous nesting intact from lift to plate release.",
      baselineVideo: "assets/videos/pos_nested_bowls_base_ext.mp4",
      baselinePoster: "assets/thumbs/pos_nested_bowls_base.jpg",
      baselineLabel: "Baseline (Portfolio A) · Protection Loss",
      oursVideo: "assets/videos/pos_nested_bowls_ext.mp4",
      oursPoster: "assets/thumbs/pos_nested_bowls.jpg",
      oursLabel: "VeriCaP (Portfolio B) · Verified PASS",
      metrics: [
        { k: "Max Lift Drift", v: "15.90 → 7.58 mm" },
        { k: "10-Seed Median Drift", v: "15.24 → 7.42 mm" },
        { k: "Protection Violations", v: "1 tick (586) → 0" },
        { k: "Task Panel Score", v: "8/10 → 9/10" }
      ]
    }
  ],

  progressionBars: [
    { label: "VeriCaP (Ours)", value: 92.7, ours: true },
    { label: "LLM-LIBERO", value: null, ours: false },
    { label: "RPent", value: null, ours: false },
    { label: "ASPIRE", value: null, ours: false },
    { label: "OpenPI π₀.₅", value: null, ours: false }
  ],

  citation: `@misc{vericap2026,
  title  = {VeriCaP: Verifiable Code as Policies for Reliable Robotic Manipulation},
  author = {Chongqing University},
  year   = {2026},
  note   = {Evaluated on LIBERO-Pro (Pos 94%, Task 94%) and Robosuite (Cross-Benchmark 90%)}
}`
};
