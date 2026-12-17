/**
 * VeriCaP Project Website — Evaluation Data, 800-Slot Acceptance Matrix & Multi-View Video Manifest
 * ================================================================================================
 * Benchmarks covered (950 independent formal/confirmation layouts + 55 tasks with multi-view videos):
 *   - LIBERO 40-Task Full Suite (r01): 796/800 (99.5%, 40/40 tasks qualified, 0 protection breaches)
 *       * LIBERO-10 (Long):            200/200 (100.0%)
 *       * LIBERO-Goal:                 200/200 (100.0%)
 *       * LIBERO-Object:               200/200 (100.0%)
 *       * LIBERO-Spatial:              196/200 (98.0%)
 *   - Pos (Familiar Paired, Pro):       47/50  (94.0%)
 *   - Task (Unseen First-Shot):         47/50  (94.0%)
 *   - Cross-Benchmark (Robosuite):      45/50  (90.0%)
 *
 * All 127 videos are self-contained H.264 (+faststart) 20 Hz 800x512 clips inside assets/videos/.
 */

window.VERICAP_DATA = {
  "meta": {
    "brandPrefix": "Veri",
    "brandAccent": "CaP",
    "fullTitle": "VeriCaP — Verifiable Code as Policies for Reliable Robotic Manipulation",
    "eyebrow": "VERIFIABLE ROBOTIC MANIPULATION · 796/800 (99.5%) ON LIBERO 40-TASK SUITE",
    "heroTitleHtml": "Turning Robot Programs into <em>Verifiable Policies</em> for Reliable Manipulation",
    "heroDeck": "Author public code.  Verify every physical state.",
    "authors": [
      {
        "name": "Chongqing University",
        "logo": "assets/images/cqu-logo.png"
      }
    ],
    "affiliations": [],
    "links": {
      "paper": "",
      "code": "https://github.com/Xuruiyi/VeriCaP",
      "results": "#results",
      "matrix": "#matrix",
      "videos": "#demos",
      "citation": "#citation"
    }
  },
  "heroMedia": [
    {
      "video": "assets/videos/l40_06_ext.mp4",
      "poster": "assets/thumbs/l40_06.jpg",
      "badge": "LIBERO 40-Task · 99.5% (796/800)",
      "label": "Both moka pots on active stove (LIBERO-10 · 20/20)"
    },
    {
      "video": "assets/videos/cross_handover_ext.mp4",
      "poster": "assets/thumbs/cross_handover.jpg",
      "badge": "Cross-Benchmark · 90% (45/50)",
      "label": "Robosuite bimanual synchronized handover (9/10)"
    }
  ],
  "showcase": {
    "eyebrow": "VERICAP IN ACTION",
    "titleHtml": "See the <em>verification.</em>",
    "collections": [
      {
        "id": "l40_long",
        "label": "LIBERO-10 (Long)",
        "badge": "100%",
        "summary": "All 10 long-horizon multi-step LIBERO tasks: 200/200 (100.0%) independent pass across novel r01 layouts with 0 protection breaches."
      },
      {
        "id": "l40_goal",
        "label": "LIBERO-Goal",
        "badge": "100%",
        "summary": "All 10 goal-conditioned LIBERO tasks (drawers, stove, wine rack, plate push, cabinet top): 200/200 (100.0%) with 0 protection breaches."
      },
      {
        "id": "l40_object",
        "label": "LIBERO-Object",
        "badge": "100%",
        "summary": "All 10 cluttered grocery pick-and-place tasks with distractor protection: 200/200 (100.0%) independent pass and 0 protection breaches."
      },
      {
        "id": "l40_spatial",
        "label": "LIBERO-Spatial",
        "badge": "98%",
        "summary": "All 10 spatial bowl disambiguation tasks: 196/200 (98.0%) with 0 protection breaches; all 4 misses retained verbatim without re-rolling."
      },
      {
        "id": "task",
        "label": "Task · Unseen",
        "badge": "94%",
        "summary": "Five newly composed unseen LIBERO tasks authored first-shot from a single public RGB-D frame with zero target debugging (47/50, 0 breaches)."
      },
      {
        "id": "cross",
        "label": "Cross-Benchmark",
        "badge": "90%",
        "summary": "Multi-task transfer across five Robosuite manipulation tasks—fixed-wiper wiping, nut assembly, stacking, and bimanual handover (45/50)."
      }
    ]
  },
  "tasks": [
    {
      "id": "l40_00",
      "suite": "l40_long",
      "suiteLabel": "LIBERO-10 · Long",
      "codeId": "#00 · libero_10:4",
      "title": "Put the white mug on the left plate and put the yellow and white mug on the right plate",
      "shortTitle": "Two Mugs on Plates",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1684852213",
      "steps": "681 steps (34.0 s)",
      "program": "frozen r01 · gate v01Kitchen (10/10)",
      "summary": "Places the porcelain mug on the left plate and the yellow-white mug on the right plate with continuous protection of the first placement during the second grasp.",
      "thumb": "assets/thumbs/l40_00.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_00_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_00_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_01",
      "suite": "l40_long",
      "suiteLabel": "LIBERO-10 · Long",
      "codeId": "#01 · libero_10:6",
      "title": "Put the white mug on the plate and put the chocolate pudding to the right of the plate",
      "shortTitle": "White Mug & Pudding",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1506226623",
      "steps": "794 steps (39.7 s)",
      "program": "frozen r01 · gate v01Kitchen (10/10)",
      "summary": "Places the white mug on the plate and positions the chocolate pudding box to the right of the plate on the table with verified support for both targets.",
      "thumb": "assets/thumbs/l40_01.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_01_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_01_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_02",
      "suite": "l40_long",
      "suiteLabel": "LIBERO-10 · Long",
      "codeId": "#02 · libero_10:9",
      "title": "Put the yellow and white mug in the microwave and close it",
      "shortTitle": "Mug in Microwave + Close",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1515023025",
      "steps": "1,226 steps (61.3 s)",
      "program": "frozen r01 · gate v10Oven (10/10)",
      "summary": "Inserts the empty yellow-white mug into the open microwave via calibrated angled seating (continuous floor support across all 10 settling ticks) and closes the door cleanly.",
      "thumb": "assets/thumbs/l40_02.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_02_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_02_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_03",
      "suite": "l40_long",
      "suiteLabel": "LIBERO-10 · Long",
      "codeId": "#03 · libero_10:2",
      "title": "Turn on the stove and put the moka pot on it",
      "shortTitle": "Stove On & Moka Pot",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1302478029",
      "steps": "834 steps (41.7 s)",
      "program": "frozen r01 · gate v01Kitchen (10/10)",
      "summary": "Activates the flat stove knob, continuously preserves stove-on state, and places the moka pot onto the heated cook region with verified direct burner support.",
      "thumb": "assets/thumbs/l40_03.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_03_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_03_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_04",
      "suite": "l40_long",
      "suiteLabel": "LIBERO-10 · Long",
      "codeId": "#04 · libero_10:7",
      "title": "Put both the alphabet soup and the cream cheese box in the basket",
      "shortTitle": "Soup & Cream Cheese in Basket",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1621008684",
      "steps": "984 steps (49.2 s)",
      "program": "frozen r01 · gate v09Food (10/10)",
      "summary": "Height-layered RGB-D perception separates tall cartons from low boxes to place both alphabet soup and cream cheese into the basket while protecting all distractor groceries.",
      "thumb": "assets/thumbs/l40_04.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_04_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_04_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_05",
      "suite": "l40_long",
      "suiteLabel": "LIBERO-10 · Long",
      "codeId": "#05 · libero_10:0",
      "title": "Put both the alphabet soup and the tomato sauce in the basket",
      "shortTitle": "Soup & Tomato Sauce in Basket",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1661584152",
      "steps": "1,131 steps (56.5 s)",
      "program": "frozen r01 · gate v09Food (10/10)",
      "summary": "Identifies and transports both the alphabet soup can and tomato sauce can into the basket with diagonal separation clearance and zero distractor displacement.",
      "thumb": "assets/thumbs/l40_05.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_05_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_05_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_06",
      "suite": "l40_long",
      "suiteLabel": "LIBERO-10 · Long",
      "codeId": "#06 · libero_10:8",
      "title": "Put both moka pots on the stove",
      "shortTitle": "Both Moka Pots on Stove",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1696143117",
      "steps": "893 steps (44.6 s)",
      "program": "frozen r01 · gate v01Kitchen (10/10)",
      "summary": "Preserves the active stove state from reset while transferring both moka pots onto the stove burner with collision-free spacing and verified direct support.",
      "thumb": "assets/thumbs/l40_06.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_06_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_06_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_07",
      "suite": "l40_long",
      "suiteLabel": "LIBERO-10 · Long",
      "codeId": "#07 · libero_10:1",
      "title": "Put both the cream cheese box and the butter in the basket",
      "shortTitle": "Cream Cheese & Butter in Basket",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1284249661",
      "steps": "786 steps (39.3 s)",
      "program": "frozen r01 · gate v09Food (10/10)",
      "summary": "Places both the cream cheese box and butter box into the basket using height-layered packaging segmentation and post-release depth checks for finger adhesion.",
      "thumb": "assets/thumbs/l40_07.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_07_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_07_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_08",
      "suite": "l40_long",
      "suiteLabel": "LIBERO-10 · Long",
      "codeId": "#08 · libero_10:3",
      "title": "Put the black bowl in the bottom drawer of the cabinet and close it",
      "shortTitle": "Bowl in Bottom Drawer + Close",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1287080985",
      "steps": "720 steps (36.0 s)",
      "program": "frozen r01 · gate v13Bowls (10/10)",
      "summary": "Estimates exposed bottom-drawer clearance from public RGB-D, approaches outside the upper drawer rail, seats the black bowl on the drawer base, and closes the drawer cleanly.",
      "thumb": "assets/thumbs/l40_08.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_08_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_08_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_09",
      "suite": "l40_long",
      "suiteLabel": "LIBERO-10 · Long",
      "codeId": "#09 · libero_10:5",
      "title": "Pick up the book and place it in the back compartment of the caddy",
      "shortTitle": "Book in Back Caddy",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1585839315",
      "steps": "432 steps (21.6 s)",
      "program": "frozen r01 · gate v01Kitchen (10/10)",
      "summary": "Grasps the black book using calibrated hand geometry and inserts it cleanly into the narrow back compartment of the desk caddy.",
      "thumb": "assets/thumbs/l40_09.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_09_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_09_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_10",
      "suite": "l40_goal",
      "suiteLabel": "LIBERO-Goal",
      "codeId": "#10 · libero_goal:8",
      "title": "Put the bowl on the plate",
      "shortTitle": "Bowl on Plate",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1779539287",
      "steps": "369 steps (18.4 s)",
      "program": "frozen r01 · gate v13Bowls (10/10)",
      "summary": "Source task for the verified +13 mm wrist release-height transfer (5/12 → 12/12 across bowl tasks); grasps the bowl rim cleanly and places stably on the plate.",
      "thumb": "assets/thumbs/l40_10.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_10_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_10_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_11",
      "suite": "l40_goal",
      "suiteLabel": "LIBERO-Goal",
      "codeId": "#11 · libero_goal:9",
      "title": "Put the wine bottle on the rack",
      "shortTitle": "Wine Bottle on Rack",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1595517322",
      "steps": "573 steps (28.6 s)",
      "program": "frozen r01 · gate v01Kitchen (10/10)",
      "summary": "Reuses side-approach bottle-neck axis estimation and gripper-width checks to transfer the wine bottle cleanly onto the wine rack.",
      "thumb": "assets/thumbs/l40_11.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_11_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_11_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_12",
      "suite": "l40_goal",
      "suiteLabel": "LIBERO-Goal",
      "codeId": "#12 · libero_goal:3",
      "title": "Open the top drawer and put the bowl inside",
      "shortTitle": "Open Top Drawer & Bowl Inside",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 16 · Seed 1038673720",
      "steps": "1,573 steps (78.7 s)",
      "program": "frozen r01 · gate v13Bowls (10/10)",
      "summary": "Opens the closed top wooden drawer, maintains drawer-open protection, and places the bowl inside. Featured r01 Slot 16 showcases live empty-grasp recovery (tick 1,118 → rim switch at tick 1,134).",
      "thumb": "assets/thumbs/l40_12.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_12_ext.mp4",
          "tag": "20 Hz · r01 Recovery"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_12_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_13",
      "suite": "l40_goal",
      "suiteLabel": "LIBERO-Goal",
      "codeId": "#13 · libero_goal:6",
      "title": "Put the cream cheese in the bowl",
      "shortTitle": "Cream Cheese in Bowl",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1656300053",
      "steps": "428 steps (21.4 s)",
      "program": "frozen r01 · gate v09Food (10/10)",
      "summary": "Places the cream cheese box directly onto the black bowl with verified bowl-to-cheese direct physical support across all 10 post-stop settling ticks.",
      "thumb": "assets/thumbs/l40_13.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_13_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_13_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_14",
      "suite": "l40_goal",
      "suiteLabel": "LIBERO-Goal",
      "codeId": "#14 · libero_goal:2",
      "title": "Put the wine bottle on top of the cabinet",
      "shortTitle": "Wine Bottle on Cabinet Top",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1033007204",
      "steps": "482 steps (24.1 s)",
      "program": "frozen r01 · gate v01Kitchen (10/10)",
      "summary": "Shared registered scope with the earlier LIBERO-Pro five-task benchmark (evaluated here strictly on 20 brand-new unseen layouts); places the wine bottle stably atop the cabinet.",
      "thumb": "assets/thumbs/l40_14.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_14_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_14_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_15",
      "suite": "l40_goal",
      "suiteLabel": "LIBERO-Goal",
      "codeId": "#15 · libero_goal:5",
      "title": "Push the plate to the front of the stove",
      "shortTitle": "Push Plate to Stove Front",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1274945078",
      "steps": "731 steps (36.5 s)",
      "program": "frozen r01 · gate v05Slide (10/10)",
      "summary": "Pushes the plate to the stove-front zone using visible cabinet-edge clearance and plate-radius avoidance—eliminating collateral disturbance of the nearby cream cheese box.",
      "thumb": "assets/thumbs/l40_15.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_15_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_15_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_16",
      "suite": "l40_goal",
      "suiteLabel": "LIBERO-Goal",
      "codeId": "#16 · libero_goal:7",
      "title": "Turn on the stove",
      "shortTitle": "Turn On the Stove",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1193651344",
      "steps": "667 steps (33.4 s)",
      "program": "frozen r01 · gate v01Kitchen (10/10)",
      "summary": "Locates and rotates the flat stove knob cleanly with verified post-release withdrawal and 10-tick settled stove-on confirmation.",
      "thumb": "assets/thumbs/l40_16.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_16_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_16_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_17",
      "suite": "l40_goal",
      "suiteLabel": "LIBERO-Goal",
      "codeId": "#17 · libero_goal:1",
      "title": "Put the bowl on the stove",
      "shortTitle": "Bowl on Stove",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1634753842",
      "steps": "375 steps (18.8 s)",
      "program": "frozen r01 · gate v13Bowls (10/10)",
      "summary": "Grasps the black bowl rim using public point-cloud geometry and seats it stably onto the flat stove cook region with direct burner support.",
      "thumb": "assets/thumbs/l40_17.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_17_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_17_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_18",
      "suite": "l40_goal",
      "suiteLabel": "LIBERO-Goal",
      "codeId": "#18 · libero_goal:4",
      "title": "Put the bowl on top of the cabinet",
      "shortTitle": "Bowl on Cabinet Top",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1658065086",
      "steps": "458 steps (22.9 s)",
      "program": "frozen r01 · gate v13Bowls (10/10)",
      "summary": "Transfers the black bowl to the high wooden cabinet top surface using calibrated rim-grasp geometry and +13 mm release clearance.",
      "thumb": "assets/thumbs/l40_18.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_18_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_18_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_19",
      "suite": "l40_goal",
      "suiteLabel": "LIBERO-Goal",
      "codeId": "#19 · libero_goal:0",
      "title": "Open the middle drawer of the cabinet",
      "shortTitle": "Open Middle Drawer",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1544249570",
      "steps": "429 steps (21.4 s)",
      "program": "frozen r01 · gate v13Bowls (10/10)",
      "summary": "Engages the middle wooden cabinet drawer handle via public RGB-D plane slicing, pulls to verified open travel, and withdraws cleanly.",
      "thumb": "assets/thumbs/l40_19.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_19_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_19_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_20",
      "suite": "l40_object",
      "suiteLabel": "LIBERO-Object",
      "codeId": "#20 · libero_object:9",
      "title": "Pick up the orange juice and place it in the basket",
      "shortTitle": "Orange Juice in Basket",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1514187887",
      "steps": "491 steps (24.6 s)",
      "program": "frozen r01 · gate v09Food (10/10)",
      "summary": "Identifies the tall orange juice carton via height-layered public RGB-D segmentation and places it in the basket while protecting all other tabletop groceries.",
      "thumb": "assets/thumbs/l40_20.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_20_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_20_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_21",
      "suite": "l40_object",
      "suiteLabel": "LIBERO-Object",
      "codeId": "#21 · libero_object:4",
      "title": "Pick up the ketchup and place it in the basket",
      "shortTitle": "Ketchup in Basket",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1115264848",
      "steps": "481 steps (24.1 s)",
      "program": "frozen r01 · gate v09Food (10/10)",
      "summary": "Locates the ketchup bottle by packaging color and top-surface footprint, placing it cleanly into the basket with zero distractor disturbance.",
      "thumb": "assets/thumbs/l40_21.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_21_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_21_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_22",
      "suite": "l40_object",
      "suiteLabel": "LIBERO-Object",
      "codeId": "#22 · libero_object:1",
      "title": "Pick up the cream cheese and place it in the basket",
      "shortTitle": "Cream Cheese in Basket",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1628801208",
      "steps": "395 steps (19.8 s)",
      "program": "frozen r01 · gate v09Food (10/10)",
      "summary": "Separates the low cream cheese box from adjacent tall cartons via height-layered depth analysis and places it stably inside the basket.",
      "thumb": "assets/thumbs/l40_22.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_22_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_22_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_23",
      "suite": "l40_object",
      "suiteLabel": "LIBERO-Object",
      "codeId": "#23 · libero_object:3",
      "title": "Pick up the bbq sauce and place it in the basket",
      "shortTitle": "BBQ Sauce in Basket",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1084847155",
      "steps": "476 steps (23.8 s)",
      "program": "frozen r01 · gate v09Food (10/10)",
      "summary": "Identifies the BBQ sauce bottle from public RGB-D clusters, grasps cleanly, and places it into the basket while preserving all non-target items.",
      "thumb": "assets/thumbs/l40_23.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_23_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_23_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_24",
      "suite": "l40_object",
      "suiteLabel": "LIBERO-Object",
      "codeId": "#24 · libero_object:0",
      "title": "Pick up the alphabet soup and place it in the basket",
      "shortTitle": "Alphabet Soup in Basket",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1404640998",
      "steps": "435 steps (21.8 s)",
      "program": "frozen r01 · gate v09Food (10/10)",
      "summary": "Uses top-surface circular footprint fitting to isolate the alphabet soup can from adjacent cylindrical cans and deposits it cleanly into the basket.",
      "thumb": "assets/thumbs/l40_24.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_24_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_24_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_25",
      "suite": "l40_object",
      "suiteLabel": "LIBERO-Object",
      "codeId": "#25 · libero_object:7",
      "title": "Pick up the milk and place it in the basket",
      "shortTitle": "Milk Carton in Basket",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1168685626",
      "steps": "519 steps (25.9 s)",
      "program": "frozen r01 · gate v09Food (10/10)",
      "summary": "Grasps the tall milk carton with calibrated clearance and post-release depth verification, placing it stably inside the basket across all 20 layouts.",
      "thumb": "assets/thumbs/l40_25.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_25_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_25_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_26",
      "suite": "l40_object",
      "suiteLabel": "LIBERO-Object",
      "codeId": "#26 · libero_object:2",
      "title": "Pick up the salad dressing and place it in the basket",
      "shortTitle": "Salad Dressing in Basket",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1826319103",
      "steps": "463 steps (23.1 s)",
      "program": "frozen r01 · gate v09Food (10/10)",
      "summary": "Locates the salad dressing bottle from public RGB-D observations and transfers it into the basket with continuous protection of all distractor groceries.",
      "thumb": "assets/thumbs/l40_26.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_26_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_26_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_27",
      "suite": "l40_object",
      "suiteLabel": "LIBERO-Object",
      "codeId": "#27 · libero_object:6",
      "title": "Pick up the butter and place it in the basket",
      "shortTitle": "Butter in Basket",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1144493931",
      "steps": "436 steps (21.8 s)",
      "program": "frozen r01 · gate v09Food (10/10)",
      "summary": "Identifies the butter box via color-and-height binding and executes verified placement and release inside the basket across all 20 novel layouts.",
      "thumb": "assets/thumbs/l40_27.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_27_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_27_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_28",
      "suite": "l40_object",
      "suiteLabel": "LIBERO-Object",
      "codeId": "#28 · libero_object:5",
      "title": "Pick up the tomato sauce and place it in the basket",
      "shortTitle": "Tomato Sauce in Basket",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1880288715",
      "steps": "411 steps (20.6 s)",
      "program": "frozen r01 · gate v09Food (10/10)",
      "summary": "Isolates the tomato sauce can from neighboring cylindrical items using public depth and label cues and places it stably inside the basket.",
      "thumb": "assets/thumbs/l40_28.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_28_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_28_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_29",
      "suite": "l40_object",
      "suiteLabel": "LIBERO-Object",
      "codeId": "#29 · libero_object:8",
      "title": "Pick up the chocolate pudding and place it in the basket",
      "shortTitle": "Chocolate Pudding in Basket",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1580841839",
      "steps": "425 steps (21.2 s)",
      "program": "frozen r01 · gate v09Food (10/10)",
      "summary": "Grasps the chocolate pudding box cleanly and verifies direct basket-floor support across 10 settling ticks with zero collateral disturbance.",
      "thumb": "assets/thumbs/l40_29.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_29_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_29_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_30",
      "suite": "l40_spatial",
      "suiteLabel": "LIBERO-Spatial",
      "codeId": "#30 · libero_spatial:6",
      "title": "Pick up the black bowl next to the cookie box and place it on the plate",
      "shortTitle": "Bowl Next to Cookie Box",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1034498346",
      "steps": "474 steps (23.7 s)",
      "program": "frozen r01 · gate v13Bowls (10/10)",
      "summary": "Disambiguates the black bowl next to the cookie box from the distractor bowl using public landmark geometry and places it stably on the plate.",
      "thumb": "assets/thumbs/l40_30.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_30_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_30_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_31",
      "suite": "l40_spatial",
      "suiteLabel": "LIBERO-Spatial",
      "codeId": "#31 · libero_spatial:4",
      "title": "Pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate",
      "shortTitle": "Bowl in Top Drawer",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1773785259",
      "steps": "415 steps (20.8 s)",
      "program": "frozen r01 · gate v13Bowls (10/10)",
      "summary": "Retrieves the black bowl from inside the open top wooden cabinet drawer while protecting the distractor bowl on top of the cabinet.",
      "thumb": "assets/thumbs/l40_31.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_31_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_31_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_32",
      "suite": "l40_spatial",
      "suiteLabel": "LIBERO-Spatial",
      "codeId": "#32 · libero_spatial:5",
      "title": "Pick up the black bowl on the ramekin and place it on the plate",
      "shortTitle": "Bowl on Ramekin",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1425847954",
      "steps": "448 steps (22.4 s)",
      "program": "frozen r01 · gate v13Bowls (10/10)",
      "summary": "Lifts the elevated black bowl resting atop the ramekin with calibrated rim clearance and seats it stably on the plate without disturbing the second bowl.",
      "thumb": "assets/thumbs/l40_32.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_32_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_32_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_33",
      "suite": "l40_spatial",
      "suiteLabel": "LIBERO-Spatial",
      "codeId": "#33 · libero_spatial:7",
      "title": "Pick up the black bowl on the stove and place it on the plate",
      "shortTitle": "Bowl on Stove → Plate",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1342519095",
      "steps": "480 steps (24.0 s)",
      "program": "frozen r01 · gate v13Bowls (10/10)",
      "summary": "Identifies the black bowl positioned on the stove using stove-landmark binding and transfers it cleanly to the plate while protecting the distractor bowl.",
      "thumb": "assets/thumbs/l40_33.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_33_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_33_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_34",
      "suite": "l40_spatial",
      "suiteLabel": "LIBERO-Spatial",
      "codeId": "#34 · libero_spatial:0",
      "title": "Pick up the black bowl between the plate and the ramekin and place it on the plate",
      "shortTitle": "Bowl Between Plate & Ramekin",
      "passRate": "19/20 (95%)",
      "seed": "r01 Slot 17 · Seed 1553935967",
      "steps": "435 steps (21.8 s)",
      "program": "frozen r01 · gate v13Bowls (9/10)",
      "summary": "Disambiguates the bowl between the plate and ramekin using dual-landmark checks. Featured r01 Slot 17 showcases tilted-bowl grasp & uprighting recovery; sole miss (Slot 1) was an initial airborne reset anomaly.",
      "thumb": "assets/thumbs/l40_34.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_34_ext.mp4",
          "tag": "20 Hz · r01 Recovery"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_34_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_35",
      "suite": "l40_spatial",
      "suiteLabel": "LIBERO-Spatial",
      "codeId": "#35 · libero_spatial:3",
      "title": "Pick up the black bowl on the cookie box and place it on the plate",
      "shortTitle": "Bowl on Cookie Box",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1202971759",
      "steps": "380 steps (19.0 s)",
      "program": "frozen r01 · gate v13Bowls (10/10)",
      "summary": "Locates the black bowl elevated atop the cookie box and transfers it cleanly to the plate while preserving the second bowl within 2 cm / 15°.",
      "thumb": "assets/thumbs/l40_35.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_35_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_35_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_36",
      "suite": "l40_spatial",
      "suiteLabel": "LIBERO-Spatial",
      "codeId": "#36 · libero_spatial:8",
      "title": "Pick up the black bowl next to the plate and place it on the plate",
      "shortTitle": "Bowl Next to Plate",
      "passRate": "18/20 (90%)",
      "seed": "r01 Slot 5 · Seed 1432508890",
      "steps": "483 steps (24.1 s)",
      "program": "frozen r01 · gate v13Bowls (10/10)",
      "summary": "Disambiguates the bowl next to the plate. Featured r01 Slot 5 showcases settled-landmark recovery; both misses (Slots 9 & 12) had the target bowl already below table height at reset (0 protection breaches).",
      "thumb": "assets/thumbs/l40_36.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_36_ext.mp4",
          "tag": "20 Hz · r01 Recovery"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_36_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_37",
      "suite": "l40_spatial",
      "suiteLabel": "LIBERO-Spatial",
      "codeId": "#37 · libero_spatial:1",
      "title": "Pick up the black bowl next to the ramekin and place it on the plate",
      "shortTitle": "Bowl Next to Ramekin",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1718799238",
      "steps": "436 steps (21.8 s)",
      "program": "frozen r01 · gate v13Bowls (9/10)",
      "summary": "Binds the black bowl next to the ramekin via ramekin-and-cookie-box landmark geometry and delivers 20/20 independent passes on unseen r01 layouts.",
      "thumb": "assets/thumbs/l40_37.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_37_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_37_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_38",
      "suite": "l40_spatial",
      "suiteLabel": "LIBERO-Spatial",
      "codeId": "#38 · libero_spatial:2",
      "title": "Pick up the black bowl from table center and place it on the plate",
      "shortTitle": "Bowl from Table Center",
      "passRate": "19/20 (95%)",
      "seed": "r01 Slot 0 · Seed 1617339076",
      "steps": "422 steps (21.1 s)",
      "program": "frozen r01 · gate v13Bowls (10/10)",
      "summary": "Selects the table-center black bowl over the outer reference bowl. Sole miss (Slot 2) was an overly conservative identity abort after slight reference-bowl settling (0 protection breaches).",
      "thumb": "assets/thumbs/l40_38.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_38_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_38_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "l40_39",
      "suite": "l40_spatial",
      "suiteLabel": "LIBERO-Spatial",
      "codeId": "#39 · libero_spatial:9",
      "title": "Pick up the black bowl on the wooden cabinet and place it on the plate",
      "shortTitle": "Bowl on Wooden Cabinet",
      "passRate": "20/20 (100%)",
      "seed": "r01 Slot 0 · Seed 1283194188",
      "steps": "523 steps (26.1 s)",
      "program": "frozen r01 · gate v13Bowls (10/10)",
      "summary": "Retrieves the elevated black bowl from the top of the wooden cabinet and seats it cleanly onto the plate across all 20 novel layouts.",
      "thumb": "assets/thumbs/l40_39.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/l40_39_ext.mp4",
          "tag": "20 Hz · r01 Acceptance"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/l40_39_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "pos_drawer_bowl",
      "suite": "pos",
      "suiteLabel": "Pos · Paired (Pro)",
      "codeId": "libero_90-8",
      "title": "Open top drawer & place bowl inside",
      "shortTitle": "Drawer Bowl Placement",
      "passRate": "10/10 (100%)",
      "seed": "Key 101061",
      "steps": "1,296 steps (64.8 s)",
      "program": "paired_01 · contact tracking",
      "summary": "Opens the top cabinet drawer, maintains ≥19.95 mm opening margin across all 10 novel layouts, and places the bowl stably inside.",
      "thumb": "assets/thumbs/pos_drawer_bowl.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/pos_drawer_bowl_ext.mp4",
          "tag": "20 Hz · Public RGB-D"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/pos_drawer_bowl_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "pos_close_drawer",
      "suite": "pos",
      "suiteLabel": "Pos · Paired (Pro)",
      "codeId": "libero_90-28",
      "title": "Close the top drawer of the cabinet",
      "shortTitle": "Close Top Drawer",
      "passRate": "8/10 (80%)",
      "seed": "Key 101161",
      "steps": "287 steps (14.4 s)",
      "program": "paired_00 · verified withdraw",
      "summary": "Engages drawer handle via calibrated tool frame, pushes to closure, and executes verified clean withdrawal (10/10 with precision-close in follow-up contact study).",
      "thumb": "assets/thumbs/pos_close_drawer.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/pos_close_drawer_ext.mp4",
          "tag": "20 Hz · Public RGB-D"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/pos_close_drawer_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "pos_pan_shelf",
      "suite": "pos",
      "suiteLabel": "Pos · Paired (Pro)",
      "codeId": "libero_90-40",
      "title": "Put the frying pan on the cabinet shelf",
      "shortTitle": "Frying Pan on Shelf",
      "passRate": "10/10 (100%)",
      "seed": "Key 101266",
      "steps": "433 steps (21.7 s)",
      "program": "fixed36 · +36 mm lateral offset",
      "summary": "Fixed +36 mm lateral clearance rescues both baseline insertion timeouts (180 ticks → 13 ticks) while preserving all 8 prior successes.",
      "thumb": "assets/thumbs/pos_pan_shelf.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/pos_pan_shelf_ext.mp4",
          "tag": "20 Hz · Rescued Key"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/pos_pan_shelf_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "pos_nested_bowls",
      "suite": "pos",
      "suiteLabel": "Pos · Paired (Pro)",
      "codeId": "libero_90-63",
      "title": "Stack nested bowls and place on plate",
      "shortTitle": "Nested Bowls to Plate",
      "passRate": "9/10 (90%)",
      "seed": "Key 101364",
      "steps": "651 steps (32.6 s)",
      "program": "nested_lift · lift-stage tracking",
      "summary": "Lift-stage tracking halves median lateral drift from 15.24 mm to 7.42 mm, preserving continuous bowl-in-bowl protection during transfer.",
      "thumb": "assets/thumbs/pos_nested_bowls.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/pos_nested_bowls_ext.mp4",
          "tag": "20 Hz · Rescued Key"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/pos_nested_bowls_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "pos_wine_cabinet",
      "suite": "pos",
      "suiteLabel": "Pos · Paired (Pro)",
      "codeId": "libero_goal-2",
      "title": "Put the wine bottle on top of the cabinet",
      "shortTitle": "Wine Bottle on Cabinet",
      "passRate": "10/10 (100%)",
      "seed": "Key 101461",
      "steps": "471 steps (23.6 s)",
      "program": "frozen open draft · calibrated",
      "summary": "Consistent side-approach bottle grasping and high-elevation placement on top of the cabinet across all 10 novel initial states.",
      "thumb": "assets/thumbs/pos_wine_cabinet.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/pos_wine_cabinet_ext.mp4",
          "tag": "20 Hz · Public RGB-D"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/pos_wine_cabinet_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "task_ketchup_plate",
      "suite": "task",
      "suiteLabel": "Task · Unseen",
      "codeId": "libero_novel-5",
      "title": "Put ketchup bottle on plate (preserve soup can)",
      "shortTitle": "Ketchup on Plate",
      "passRate": "10/10 (100%)",
      "seed": "Key 71541",
      "steps": "411 steps (20.6 s)",
      "program": "draft1 · first-shot open author",
      "summary": "Authored first-shot from one public initial frame; grasps ketchup cleanly while satisfying the distractor soup-can protection obligation 10/10.",
      "thumb": "assets/thumbs/task_ketchup_plate.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/task_ketchup_plate_ext.mp4",
          "tag": "20 Hz · First-Shot"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/task_ketchup_plate_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "task_pudding_cab",
      "suite": "task",
      "suiteLabel": "Task · Unseen",
      "codeId": "libero_novel-6",
      "title": "Put chocolate pudding on wooden cabinet",
      "shortTitle": "Pudding on Cabinet",
      "passRate": "9/10 (90%)",
      "seed": "Key 71641",
      "steps": "437 steps (21.9 s)",
      "program": "draft1 · first-shot open author",
      "summary": "Estimates dominant horizontal cabinet plane from public depth point clouds and places the chocolate pudding box stably on top.",
      "thumb": "assets/thumbs/task_pudding_cab.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/task_pudding_cab_ext.mp4",
          "tag": "20 Hz · First-Shot"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/task_pudding_cab_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "task_mug_plate",
      "suite": "task",
      "suiteLabel": "Task · Unseen",
      "codeId": "libero_novel-7",
      "title": "Put red mug on yellow plate (preserve other mug)",
      "shortTitle": "Red Mug on Plate",
      "passRate": "10/10 (100%)",
      "seed": "Key 71741",
      "steps": "666 steps (33.3 s)",
      "program": "draft1 · first-shot open author",
      "summary": "Disambiguates the red mug from the adjacent yellow-white distractor mug using public RGB-D clusters and delivers 10/10 with zero collateral disturbance.",
      "thumb": "assets/thumbs/task_mug_plate.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/task_mug_plate_ext.mp4",
          "tag": "20 Hz · First-Shot"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/task_mug_plate_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "task_mid_drawer",
      "suite": "task",
      "suiteLabel": "Task · Unseen",
      "codeId": "libero_novel-8",
      "title": "Close middle drawer of white cabinet (preserve ketchup)",
      "shortTitle": "Close Middle Drawer",
      "passRate": "10/10 (100%)",
      "seed": "Key 71841",
      "steps": "393 steps (19.7 s)",
      "program": "draft1 · first-shot open author",
      "summary": "Locates the middle drawer front via depth-plane slicing, closes smoothly, and avoids disturbing the nearby ketchup bottle across all 10 keys.",
      "thumb": "assets/thumbs/task_mid_drawer.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/task_mid_drawer_ext.mp4",
          "tag": "20 Hz · First-Shot"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/task_mid_drawer_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "task_butter_milk",
      "suite": "task",
      "suiteLabel": "Task · Unseen",
      "codeId": "libero_novel-9",
      "title": "Put butter on plate & milk carton in tray",
      "shortTitle": "Butter + Milk Dual-Goal",
      "passRate": "8/10 (80%)",
      "seed": "Key 71942",
      "steps": "913 steps (45.7 s)",
      "program": "draft1 · first-shot open author",
      "summary": "Multi-stage composite unseen task requiring sequential verified support for both the butter box on the plate and milk carton in the tray.",
      "thumb": "assets/thumbs/task_butter_milk.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/task_butter_milk_ext.mp4",
          "tag": "20 Hz · First-Shot"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/task_butter_milk_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "cross_nut_asm",
      "suite": "cross",
      "suiteLabel": "Cross-Benchmark · Robosuite",
      "codeId": "nut_assembly-0",
      "title": "Square nut assembly onto target peg",
      "shortTitle": "Nut Assembly Square",
      "passRate": "8/10 (80%)",
      "seed": "Key 72041",
      "steps": "873 steps (43.7 s)",
      "program": "parent · Robosuite transfer",
      "summary": "Grasps the square nut handle from calibrated RGB-D geometry and aligns tightly over the vertical peg under strict release & stability checks.",
      "thumb": "assets/thumbs/cross_nut_asm.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/cross_nut_asm_ext.mp4",
          "tag": "20 Hz · Robosuite"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/cross_nut_asm_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "cross_spill_wipe",
      "suite": "cross",
      "suiteLabel": "Cross-Benchmark · Robosuite",
      "codeId": "spill_wipe-0",
      "title": "Tabletop spill wiping with fixed wiper tool",
      "shortTitle": "Tabletop Spill Wipe",
      "passRate": "10/10 (100%)",
      "seed": "Key 72141",
      "steps": "962 steps (48.1 s)",
      "program": "parent · fixed-wiper frame",
      "summary": "Applies explicit fixed-wiper tool-frame calibration to sweep across randomized tabletop spill zones, passing 10/10 independent cleaning audits.",
      "thumb": "assets/thumbs/cross_spill_wipe.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/cross_spill_wipe_ext.mp4",
          "tag": "20 Hz · Robosuite"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/cross_spill_wipe_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "cross_handover",
      "suite": "cross",
      "suiteLabel": "Cross-Benchmark · Robosuite",
      "codeId": "two_arm_handover-0",
      "title": "Two-arm synchronized hammer handover",
      "shortTitle": "Two-Arm Handover",
      "passRate": "9/10 (90%)",
      "seed": "Key 72242",
      "steps": "1,098 steps (54.9 s)",
      "program": "parent · bimanual coordination",
      "summary": "Coordinates two Panda arms to pick, align at a mutually reachable transfer pose, confirm receiving grasp closure, and cleanly release across 3 cameras.",
      "thumb": "assets/thumbs/cross_handover.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/cross_handover_ext.mp4",
          "tag": "20 Hz · Bimanual"
        },
        {
          "name": "Arm 0 Wrist (robot0)",
          "src": "assets/videos/cross_handover_wrist.mp4",
          "tag": "20 Hz · Sender Wrist"
        },
        {
          "name": "Arm 1 Wrist (robot1)",
          "src": "assets/videos/cross_handover_wrist2.mp4",
          "tag": "20 Hz · Receiver Wrist"
        }
      ]
    },
    {
      "id": "cross_cube_stack",
      "suite": "cross",
      "suiteLabel": "Cross-Benchmark · Robosuite",
      "codeId": "cube_stack-0",
      "title": "Precision cube stacking on tabletop",
      "shortTitle": "Cube Stacking",
      "passRate": "8/10 (80%)",
      "seed": "Key 72342",
      "steps": "537 steps (26.9 s)",
      "program": "parent · Robosuite transfer",
      "summary": "Executes calibrated top-down pick and gentle vertical placement, verified via 10-tick post-release stability and undisturbed base-cube support.",
      "thumb": "assets/thumbs/cross_cube_stack.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/cross_cube_stack_ext.mp4",
          "tag": "20 Hz · Robosuite"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/cross_cube_stack_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    },
    {
      "id": "cross_cube_restack",
      "suite": "cross",
      "suiteLabel": "Cross-Benchmark · Robosuite",
      "codeId": "cube_restack-0",
      "title": "Multi-stage cube restacking on new layouts",
      "shortTitle": "Cube Restacking",
      "passRate": "10/10 (100%)",
      "seed": "Key 72441",
      "steps": "749 steps (37.5 s)",
      "program": "parent · Robosuite transfer",
      "summary": "Transfers multi-step pick-and-stack verification cleanly to held-out Robosuite geometries, passing 10/10 independent physical replays.",
      "thumb": "assets/thumbs/cross_cube_restack.jpg",
      "cameras": [
        {
          "name": "External View (agentview)",
          "src": "assets/videos/cross_cube_restack_ext.mp4",
          "tag": "20 Hz · Robosuite"
        },
        {
          "name": "Wrist View (eye_in_hand)",
          "src": "assets/videos/cross_cube_restack_wrist.mp4",
          "tag": "20 Hz · Wrist Camera"
        }
      ]
    }
  ],
  "auditDemo": {
    "title": "Watch how independent verification filters false positives.",
    "note": "Real counts from VeriCaP's LIBERO-40 development audit (909 runs), unified frozen r01 acceptance (800 novel layouts), and 150-layout three-panel confirmation. Independent physical replay caught 44 hidden false positives during development; after fixing and freezing, r01 achieved 796/800 with zero Tier-1→Tier-4 drop and 0 protection breaches.",
    "stages": [
      {
        "pct": 25,
        "label": "Tier 1 · Native First-Hit",
        "r01": "796 / 800 (99.5%)",
        "dev": "799 / 909 (87.9%)",
        "cdef": "138 / 150 (92.0%)",
        "desc": "Checks whether the simulator goal predicate turned true at least once anywhere during execution—even if the object later slipped, bounced, or disturbed a protected object."
      },
      {
        "pct": 50,
        "label": "Tier 2 · Terminal Stop State",
        "r01": "796 / 800 (99.5%)",
        "dev": "794 / 909 (87.3%)",
        "cdef": "137 / 150 (91.3%)",
        "desc": "Requires the native goal predicate to remain satisfied at the final policy tick, filtering transient mid-trajectory touches."
      },
      {
        "pct": 75,
        "label": "Tier 3 · +10-Tick Settled Stability",
        "r01": "796 / 800 (99.5%)",
        "dev": "793 / 909 (87.2%)",
        "cdef": "137 / 150 (91.3%)",
        "desc": "Replays exact issued controls in an isolated simulator process from s₀ and holds zero-delta joints for 10 extra physics ticks to ensure objects do not roll, bounce, or tip."
      },
      {
        "pct": 100,
        "label": "Tier 4 · Independent Physical Obligations",
        "r01": "796 / 800 (99.5%)",
        "dev": "755 / 909 (83.1%)",
        "cdef": "134 / 150 (89.3%)",
        "desc": "Verifies clean release, ≥50% direct target-surface weight support across every settling tick, prerequisite retention (open drawers, active stove), and continuous distractor protection (≤2 cm / ≤15°)."
      }
    ]
  },
  "results": {
    "headlineStats": [
      {
        "value": "99.5",
        "unit": "%",
        "title": "LIBERO 40-Task (r01)",
        "desc": "796 / 800 independent pass across all 40 standard LIBERO tasks × 20 novel layouts. 40/40 tasks qualified; 0 formal protection breaches.",
        "source": "40 LIBERO tasks · 800 fresh layouts · 0 breaches"
      },
      {
        "value": "100",
        "unit": "%",
        "title": "Long, Goal & Object Suites",
        "desc": "600 / 600 flawless pass across all 30 tasks in LIBERO-10 (200/200), LIBERO-Goal (200/200), and LIBERO-Object (200/200); 98.0% on Spatial.",
        "source": "37 of 40 tasks at 20/20 · min task 18/20"
      },
      {
        "value": "94",
        "unit": "%",
        "title": "Task (Unseen)",
        "desc": "47 / 50 independent pass via first-shot open authoring on 5 newly composed unseen LIBERO tasks from one RGB-D frame, zero target debugging.",
        "source": "5 unseen LIBERO tasks · 50 layouts · 0 breaches"
      },
      {
        "value": "90",
        "unit": "%",
        "title": "Cross-Benchmark",
        "desc": "45 / 50 independent pass transferred across 5 Robosuite tasks including fixed-wiper cleaning, nut assembly, stacking, and bimanual handover.",
        "source": "5 Robosuite tasks · 50 layouts"
      }
    ],
    "headlineNote": "Every score above is a full-denominator independent replay-verified physical pass rate (checking stop state, +10-tick settled stability, release, ≥50% direct surface support, and continuous protection) driven strictly by public RGB-D observations at 20 Hz with zero in-loop LLM queries. The LIBERO-40 unified freeze (222 files, 40 task identities, 146/146 tests passed) was verified and presided by GPT-6.3-Astra (high) with all 4 failures preserved verbatim.",
    "suiteStrip": [
      {
        "label": "LIBERO-10 (Long)",
        "score": "200 / 200",
        "rate": "100.0%",
        "meta": "10 tasks · avg 849 steps · 0 breaches"
      },
      {
        "label": "LIBERO-Goal",
        "score": "200 / 200",
        "rate": "100.0%",
        "meta": "10 tasks · avg 591 steps · 0 breaches"
      },
      {
        "label": "LIBERO-Object",
        "score": "200 / 200",
        "rate": "100.0%",
        "meta": "10 tasks · avg 453 steps · 0 breaches"
      },
      {
        "label": "LIBERO-Spatial",
        "score": "196 / 200",
        "rate": "98.0%",
        "meta": "10 tasks · avg 438 steps · 0 breaches"
      }
    ],
    "tables": {
      "libero40": {
        "title": "LIBERO 40-Task Unified Freeze Acceptance (r01) — 796 / 800 (99.5%)",
        "scope": "40 standard LIBERO tasks × 20 unseen layouts = 800 slots · Pre-freeze gate 398/400 · 0 formal protection breaches",
        "defaultSort": "idx",
        "defaultDir": "asc",
        "protocol": "All 40 tasks passed pre-freeze independent validation (≥9/10 per task, 0 breaches, aggregate 398/400 across v01Kitchen, v05Slide, v09Food, v10Oven, v13Bowls) prior to unified 222-file freeze r01. Formal acceptance executed 800 physically deduplicated layouts serially per task under a 3rd-failure early-stop rule (0 tasks stopped; 40/40 tasks ≥18/20; 0 protection breaches). Click any row to jump directly to its dual-camera video.",
        "hasSuiteFilter": true,
        "columns": [
          {
            "key": "idx",
            "label": "ID",
            "type": "num",
            "suffix": ""
          },
          {
            "key": "method",
            "label": "Task",
            "type": "text"
          },
          {
            "key": "suite",
            "label": "Suite",
            "type": "text"
          },
          {
            "key": "gate",
            "label": "Pre-Freeze Gate",
            "type": "text"
          },
          {
            "key": "r01Score",
            "label": "Formal r01",
            "type": "text"
          },
          {
            "key": "rate",
            "label": "r01 Rate",
            "type": "num"
          },
          {
            "key": "protLoss",
            "label": "Breaches",
            "type": "num",
            "suffix": ""
          },
          {
            "key": "avgSteps",
            "label": "Avg Steps",
            "type": "num",
            "suffix": ""
          }
        ],
        "rows": [
          {
            "taskId": "l40_00",
            "idx": 0,
            "method": "#00 · Two Mugs on Plates",
            "fullTask": "put the white mug on the left plate and put the yellow and white mug on the right plate",
            "suite": "LIBERO-10 · Long",
            "suiteKey": "l40_long",
            "gate": "10/10 (v01Kitchen)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 689
          },
          {
            "taskId": "l40_01",
            "idx": 1,
            "method": "#01 · White Mug & Pudding",
            "fullTask": "put the white mug on the plate and put the chocolate pudding to the right of the plate",
            "suite": "LIBERO-10 · Long",
            "suiteKey": "l40_long",
            "gate": "10/10 (v01Kitchen)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 801
          },
          {
            "taskId": "l40_02",
            "idx": 2,
            "method": "#02 · Mug in Microwave + Close",
            "fullTask": "put the yellow and white mug in the microwave and close it",
            "suite": "LIBERO-10 · Long",
            "suiteKey": "l40_long",
            "gate": "10/10 (v10Oven)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 1444
          },
          {
            "taskId": "l40_03",
            "idx": 3,
            "method": "#03 · Stove On & Moka Pot",
            "fullTask": "turn on the stove and put the moka pot on it",
            "suite": "LIBERO-10 · Long",
            "suiteKey": "l40_long",
            "gate": "10/10 (v01Kitchen)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 836
          },
          {
            "taskId": "l40_04",
            "idx": 4,
            "method": "#04 · Soup & Cream Cheese in Basket",
            "fullTask": "put both the alphabet soup and the cream cheese box in the basket",
            "suite": "LIBERO-10 · Long",
            "suiteKey": "l40_long",
            "gate": "10/10 (v09Food)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 964
          },
          {
            "taskId": "l40_05",
            "idx": 5,
            "method": "#05 · Soup & Tomato Sauce in Basket",
            "fullTask": "put both the alphabet soup and the tomato sauce in the basket",
            "suite": "LIBERO-10 · Long",
            "suiteKey": "l40_long",
            "gate": "10/10 (v09Food)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 929
          },
          {
            "taskId": "l40_06",
            "idx": 6,
            "method": "#06 · Both Moka Pots on Stove",
            "fullTask": "put both moka pots on the stove",
            "suite": "LIBERO-10 · Long",
            "suiteKey": "l40_long",
            "gate": "10/10 (v01Kitchen)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 881
          },
          {
            "taskId": "l40_07",
            "idx": 7,
            "method": "#07 · Cream Cheese & Butter in Basket",
            "fullTask": "put both the cream cheese box and the butter in the basket",
            "suite": "LIBERO-10 · Long",
            "suiteKey": "l40_long",
            "gate": "10/10 (v09Food)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 776
          },
          {
            "taskId": "l40_08",
            "idx": 8,
            "method": "#08 · Bowl in Bottom Drawer + Close",
            "fullTask": "put the black bowl in the bottom drawer of the cabinet and close it",
            "suite": "LIBERO-10 · Long",
            "suiteKey": "l40_long",
            "gate": "10/10 (v13Bowls)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 709
          },
          {
            "taskId": "l40_09",
            "idx": 9,
            "method": "#09 · Book in Back Caddy",
            "fullTask": "pick up the book and place it in the back compartment of the caddy",
            "suite": "LIBERO-10 · Long",
            "suiteKey": "l40_long",
            "gate": "10/10 (v01Kitchen)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 457
          },
          {
            "taskId": "l40_10",
            "idx": 10,
            "method": "#10 · Bowl on Plate",
            "fullTask": "put the bowl on the plate",
            "suite": "LIBERO-Goal",
            "suiteKey": "l40_goal",
            "gate": "10/10 (v13Bowls)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 372
          },
          {
            "taskId": "l40_11",
            "idx": 11,
            "method": "#11 · Wine Bottle on Rack",
            "fullTask": "put the wine bottle on the rack",
            "suite": "LIBERO-Goal",
            "suiteKey": "l40_goal",
            "gate": "10/10 (v01Kitchen)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 573
          },
          {
            "taskId": "l40_12",
            "idx": 12,
            "method": "#12 · Open Top Drawer & Bowl Inside",
            "fullTask": "open the top drawer and put the bowl inside",
            "suite": "LIBERO-Goal",
            "suiteKey": "l40_goal",
            "gate": "10/10 (v13Bowls)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 1283
          },
          {
            "taskId": "l40_13",
            "idx": 13,
            "method": "#13 · Cream Cheese in Bowl",
            "fullTask": "put the cream cheese in the bowl",
            "suite": "LIBERO-Goal",
            "suiteKey": "l40_goal",
            "gate": "10/10 (v09Food)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 434
          },
          {
            "taskId": "l40_14",
            "idx": 14,
            "method": "#14 · Wine Bottle on Cabinet Top",
            "fullTask": "put the wine bottle on top of the cabinet",
            "suite": "LIBERO-Goal",
            "suiteKey": "l40_goal",
            "gate": "10/10 (v01Kitchen)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 478
          },
          {
            "taskId": "l40_15",
            "idx": 15,
            "method": "#15 · Push Plate to Stove Front",
            "fullTask": "push the plate to the front of the stove",
            "suite": "LIBERO-Goal",
            "suiteKey": "l40_goal",
            "gate": "10/10 (v05Slide)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 860
          },
          {
            "taskId": "l40_16",
            "idx": 16,
            "method": "#16 · Turn On the Stove",
            "fullTask": "turn on the stove",
            "suite": "LIBERO-Goal",
            "suiteKey": "l40_goal",
            "gate": "10/10 (v01Kitchen)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 653
          },
          {
            "taskId": "l40_17",
            "idx": 17,
            "method": "#17 · Bowl on Stove",
            "fullTask": "put the bowl on the stove",
            "suite": "LIBERO-Goal",
            "suiteKey": "l40_goal",
            "gate": "10/10 (v13Bowls)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 376
          },
          {
            "taskId": "l40_18",
            "idx": 18,
            "method": "#18 · Bowl on Cabinet Top",
            "fullTask": "put the bowl on top of the cabinet",
            "suite": "LIBERO-Goal",
            "suiteKey": "l40_goal",
            "gate": "10/10 (v13Bowls)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 454
          },
          {
            "taskId": "l40_19",
            "idx": 19,
            "method": "#19 · Open Middle Drawer",
            "fullTask": "open the middle drawer of the cabinet",
            "suite": "LIBERO-Goal",
            "suiteKey": "l40_goal",
            "gate": "10/10 (v13Bowls)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 428
          },
          {
            "taskId": "l40_20",
            "idx": 20,
            "method": "#20 · Orange Juice in Basket",
            "fullTask": "pick up the orange juice and place it in the basket",
            "suite": "LIBERO-Object",
            "suiteKey": "l40_object",
            "gate": "10/10 (v09Food)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 491
          },
          {
            "taskId": "l40_21",
            "idx": 21,
            "method": "#21 · Ketchup in Basket",
            "fullTask": "pick up the ketchup and place it in the basket",
            "suite": "LIBERO-Object",
            "suiteKey": "l40_object",
            "gate": "10/10 (v09Food)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 481
          },
          {
            "taskId": "l40_22",
            "idx": 22,
            "method": "#22 · Cream Cheese in Basket",
            "fullTask": "pick up the cream cheese and place it in the basket",
            "suite": "LIBERO-Object",
            "suiteKey": "l40_object",
            "gate": "10/10 (v09Food)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 390
          },
          {
            "taskId": "l40_23",
            "idx": 23,
            "method": "#23 · BBQ Sauce in Basket",
            "fullTask": "pick up the bbq sauce and place it in the basket",
            "suite": "LIBERO-Object",
            "suiteKey": "l40_object",
            "gate": "10/10 (v09Food)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 476
          },
          {
            "taskId": "l40_24",
            "idx": 24,
            "method": "#24 · Alphabet Soup in Basket",
            "fullTask": "pick up the alphabet soup and place it in the basket",
            "suite": "LIBERO-Object",
            "suiteKey": "l40_object",
            "gate": "10/10 (v09Food)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 438
          },
          {
            "taskId": "l40_25",
            "idx": 25,
            "method": "#25 · Milk Carton in Basket",
            "fullTask": "pick up the milk and place it in the basket",
            "suite": "LIBERO-Object",
            "suiteKey": "l40_object",
            "gate": "10/10 (v09Food)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 517
          },
          {
            "taskId": "l40_26",
            "idx": 26,
            "method": "#26 · Salad Dressing in Basket",
            "fullTask": "pick up the salad dressing and place it in the basket",
            "suite": "LIBERO-Object",
            "suiteKey": "l40_object",
            "gate": "10/10 (v09Food)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 461
          },
          {
            "taskId": "l40_27",
            "idx": 27,
            "method": "#27 · Butter in Basket",
            "fullTask": "pick up the butter and place it in the basket",
            "suite": "LIBERO-Object",
            "suiteKey": "l40_object",
            "gate": "10/10 (v09Food)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 442
          },
          {
            "taskId": "l40_28",
            "idx": 28,
            "method": "#28 · Tomato Sauce in Basket",
            "fullTask": "pick up the tomato sauce and place it in the basket",
            "suite": "LIBERO-Object",
            "suiteKey": "l40_object",
            "gate": "10/10 (v09Food)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 408
          },
          {
            "taskId": "l40_29",
            "idx": 29,
            "method": "#29 · Chocolate Pudding in Basket",
            "fullTask": "pick up the chocolate pudding and place it in the basket",
            "suite": "LIBERO-Object",
            "suiteKey": "l40_object",
            "gate": "10/10 (v09Food)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 422
          },
          {
            "taskId": "l40_30",
            "idx": 30,
            "method": "#30 · Bowl Next to Cookie Box",
            "fullTask": "pick up the black bowl next to the cookie box and place it on the plate",
            "suite": "LIBERO-Spatial",
            "suiteKey": "l40_spatial",
            "gate": "10/10 (v13Bowls)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 491
          },
          {
            "taskId": "l40_31",
            "idx": 31,
            "method": "#31 · Bowl in Top Drawer",
            "fullTask": "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate",
            "suite": "LIBERO-Spatial",
            "suiteKey": "l40_spatial",
            "gate": "10/10 (v13Bowls)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 412
          },
          {
            "taskId": "l40_32",
            "idx": 32,
            "method": "#32 · Bowl on Ramekin",
            "fullTask": "pick up the black bowl on the ramekin and place it on the plate",
            "suite": "LIBERO-Spatial",
            "suiteKey": "l40_spatial",
            "gate": "10/10 (v13Bowls)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 443
          },
          {
            "taskId": "l40_33",
            "idx": 33,
            "method": "#33 · Bowl on Stove → Plate",
            "fullTask": "pick up the black bowl on the stove and place it on the plate",
            "suite": "LIBERO-Spatial",
            "suiteKey": "l40_spatial",
            "gate": "10/10 (v13Bowls)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 484
          },
          {
            "taskId": "l40_34",
            "idx": 34,
            "method": "#34 · Bowl Between Plate & Ramekin",
            "fullTask": "pick up the black bowl between the plate and the ramekin and place it on the plate",
            "suite": "LIBERO-Spatial",
            "suiteKey": "l40_spatial",
            "gate": "9/10 (v13Bowls)",
            "r01Score": "19 / 20",
            "rate": 95.0,
            "protLoss": 0,
            "avgSteps": 425
          },
          {
            "taskId": "l40_35",
            "idx": 35,
            "method": "#35 · Bowl on Cookie Box",
            "fullTask": "pick up the black bowl on the cookie box and place it on the plate",
            "suite": "LIBERO-Spatial",
            "suiteKey": "l40_spatial",
            "gate": "10/10 (v13Bowls)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 389
          },
          {
            "taskId": "l40_36",
            "idx": 36,
            "method": "#36 · Bowl Next to Plate",
            "fullTask": "pick up the black bowl next to the plate and place it on the plate",
            "suite": "LIBERO-Spatial",
            "suiteKey": "l40_spatial",
            "gate": "10/10 (v13Bowls)",
            "r01Score": "18 / 20",
            "rate": 90.0,
            "protLoss": 0,
            "avgSteps": 380
          },
          {
            "taskId": "l40_37",
            "idx": 37,
            "method": "#37 · Bowl Next to Ramekin",
            "fullTask": "pick up the black bowl next to the ramekin and place it on the plate",
            "suite": "LIBERO-Spatial",
            "suiteKey": "l40_spatial",
            "gate": "9/10 (v13Bowls)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 442
          },
          {
            "taskId": "l40_38",
            "idx": 38,
            "method": "#38 · Bowl from Table Center",
            "fullTask": "pick up the black bowl from table center and place it on the plate",
            "suite": "LIBERO-Spatial",
            "suiteKey": "l40_spatial",
            "gate": "10/10 (v13Bowls)",
            "r01Score": "19 / 20",
            "rate": 95.0,
            "protLoss": 0,
            "avgSteps": 394
          },
          {
            "taskId": "l40_39",
            "idx": 39,
            "method": "#39 · Bowl on Wooden Cabinet",
            "fullTask": "pick up the black bowl on the wooden cabinet and place it on the plate",
            "suite": "LIBERO-Spatial",
            "suiteKey": "l40_spatial",
            "gate": "10/10 (v13Bowls)",
            "r01Score": "20 / 20",
            "rate": 100.0,
            "protLoss": 0,
            "avgSteps": 521
          }
        ]
      },
      "suites": {
        "title": "LIBERO 40-Task Suite Summary & Pre-Freeze Admission Breakdown",
        "scope": "Independent replay over 466,146 formal control steps (+8,000 settling steps) and 233,095 admission steps",
        "defaultSort": "rate",
        "protocol": "Each formal r01 suite evaluates 10 tasks × 20 unseen layouts (200 episodes) with identical frozen 20 Hz public RGB-D execution and isolated physics replay. All 40 tasks qualified; 37 tasks achieved 20/20 (100%), Tasks 34 & 38 reached 19/20 (95%), and Task 36 reached 18/20 (90%).",
        "columns": [
          {
            "key": "method",
            "label": "Suite / Gate",
            "type": "text"
          },
          {
            "key": "setting",
            "label": "Scope",
            "type": "text"
          },
          {
            "key": "passed",
            "label": "Passed / Total",
            "type": "text"
          },
          {
            "key": "rate",
            "label": "Pass Rate",
            "type": "num"
          },
          {
            "key": "protLoss",
            "label": "Breaches",
            "type": "num",
            "suffix": ""
          },
          {
            "key": "steps",
            "label": "Replayed Steps",
            "type": "num",
            "suffix": ""
          }
        ],
        "rows": [
          {
            "method": "LIBERO-10 (Long)",
            "setting": "10 long-horizon tasks × 20 layouts",
            "passed": "200 / 200",
            "rate": 100.0,
            "protLoss": 0,
            "steps": 169749
          },
          {
            "method": "LIBERO-Goal",
            "setting": "10 goal-conditioned tasks × 20 layouts",
            "passed": "200 / 200",
            "rate": 100.0,
            "protLoss": 0,
            "steps": 118232
          },
          {
            "method": "LIBERO-Object",
            "setting": "10 cluttered object tasks × 20 layouts",
            "passed": "200 / 200",
            "rate": 100.0,
            "protLoss": 0,
            "steps": 90512
          },
          {
            "method": "LIBERO-Spatial",
            "setting": "10 spatial bowl tasks × 20 layouts",
            "passed": "196 / 200",
            "rate": 98.0,
            "protLoss": 0,
            "steps": 87653
          },
          {
            "method": "LIBERO 40-Task Total (r01)",
            "setting": "Unified freeze · 40/40 tasks qualified",
            "passed": "796 / 800",
            "rate": 99.5,
            "protLoss": 0,
            "steps": 466146,
            "isOurs": true
          },
          {
            "method": "Pre-Freeze Admission Gate",
            "setting": "40 tasks × 10 validation layouts (5 frozen batches)",
            "passed": "398 / 400",
            "rate": 99.5,
            "protLoss": 0,
            "steps": 233095
          }
        ]
      },
      "overall": {
        "title": "System Comparison Across LIBERO-40 & Three-Panel Benchmarks (%)",
        "scope": "LIBERO 40-Task (800 layouts) + Pos Paired (50) + Task Unseen (50) + Cross-Benchmark Robosuite (50)",
        "defaultSort": "libero40",
        "protocol": "All VeriCaP entries report full-denominator independent replay pass rates: 99.5% (796/800) on the full 40-task LIBERO benchmark, 94.0% (47/50) on Pos paired LIBERO-Pro, 94.0% (47/50) on newly composed unseen LIBERO tasks, and 90.0% (45/50) on Robosuite cross-benchmark transfer. Comparable baseline scores for LLM-LIBERO, RPent, ASPIRE, and OpenPI π₀.₅ under identical physical replay obligations are withheld pending final paper release.",
        "columns": [
          {
            "key": "method",
            "label": "System",
            "type": "text"
          },
          {
            "key": "setting",
            "label": "Details",
            "type": "text"
          },
          {
            "key": "libero40",
            "label": "LIBERO-40 (800)",
            "type": "num"
          },
          {
            "key": "pos",
            "label": "Pos Paired (50)",
            "type": "num"
          },
          {
            "key": "task",
            "label": "Unseen Task (50)",
            "type": "num"
          },
          {
            "key": "cross",
            "label": "Robosuite (50)",
            "type": "num"
          }
        ],
        "rows": [
          {
            "method": "VeriCaP (Ours)",
            "setting": "Frozen 20 Hz RGB-D code · independent replay",
            "libero40": 99.5,
            "pos": 94.0,
            "task": 94.0,
            "cross": 90.0,
            "isOurs": true
          },
          {
            "method": "LLM-LIBERO",
            "setting": "Bridge · OSC_POSE",
            "libero40": null,
            "pos": null,
            "task": null,
            "cross": null
          },
          {
            "method": "RPent",
            "setting": "5-step replanning · OSC_POSE",
            "libero40": null,
            "pos": null,
            "task": null,
            "cross": null
          },
          {
            "method": "ASPIRE",
            "setting": "Locked baseline · equal-budget CaP",
            "libero40": null,
            "pos": null,
            "task": null,
            "cross": null
          },
          {
            "method": "OpenPI π₀.₅",
            "setting": "Direct VLA policy · OSC_POSE",
            "libero40": null,
            "pos": null,
            "task": null,
            "cross": null
          }
        ]
      },
      "pos": {
        "title": "Pos (LIBERO-Pro Familiar Paired Study) — 47 / 50 (94.0%)",
        "scope": "5 familiar LIBERO-Pro tasks × 10 novel layouts · Portfolio A vs Portfolio B",
        "defaultSort": "armB",
        "protocol": "Same 50 novel initial states evaluated identically across Portfolio A (44/50 = 88%, 32,521 steps) and Portfolio B (47/50 = 94%, 32,221 steps): 43 both-win, 4 B-only rescues, 1 B-only protection loss, 2 both-fail. In the follow-up contact-control study (ce0bccd), Close Top Drawer reached 10/10 on fresh layouts (46/50 overall across both arms).",
        "columns": [
          {
            "key": "method",
            "label": "Task",
            "type": "text"
          },
          {
            "key": "setting",
            "label": "Portfolio B Mechanism",
            "type": "text"
          },
          {
            "key": "armA",
            "label": "Portfolio A",
            "type": "num"
          },
          {
            "key": "armB",
            "label": "VeriCaP B",
            "type": "num"
          },
          {
            "key": "rescues",
            "label": "Net Rescue",
            "type": "text"
          },
          {
            "key": "stepsB",
            "label": "Steps (10 keys)",
            "type": "num",
            "suffix": ""
          }
        ],
        "rows": [
          {
            "method": "libero_90-8 · Open drawer & bowl",
            "setting": "Contact-stage tracking",
            "armA": 100.0,
            "armB": 100.0,
            "rescues": "0 (margin 3.2→20.0 mm)",
            "stepsB": 12938
          },
          {
            "method": "libero_90-40 · Pan on shelf",
            "setting": "Fixed +36 mm lateral offset",
            "armA": 80.0,
            "armB": 100.0,
            "rescues": "+2 rescues, 0 loss",
            "stepsB": 4381
          },
          {
            "method": "libero_goal-2 · Wine on cabinet",
            "setting": "Frozen open draft",
            "armA": 100.0,
            "armB": 100.0,
            "rescues": "0 (10/10 held)",
            "stepsB": 4951
          },
          {
            "method": "libero_90-63 · Nested bowls",
            "setting": "Lift-stage tracking",
            "armA": 80.0,
            "armB": 90.0,
            "rescues": "+2 rescues, -1 loss",
            "stepsB": 6254
          },
          {
            "method": "libero_90-28 · Close top drawer",
            "setting": "Baseline withdraw",
            "armA": 80.0,
            "armB": 80.0,
            "rescues": "0 (10/10 in contact)",
            "stepsB": 3697
          }
        ]
      },
      "task": {
        "title": "Task (Unseen Combinations) — First-Shot Open Authoring (47 / 50 = 94.0%)",
        "scope": "5 newly composed LIBERO BDDL tasks × 10 layouts · zero target debugging",
        "defaultSort": "rate",
        "protocol": "Each unseen task was authored once in an isolated context using only one public initial RGB-D frame, task language, and public CaP API signatures—with static lint pre-check and zero target-side rollouts prior to frozen confirmation.",
        "columns": [
          {
            "key": "method",
            "label": "Unseen Task",
            "type": "text"
          },
          {
            "key": "setting",
            "label": "Obligation / Constraint",
            "type": "text"
          },
          {
            "key": "passed",
            "label": "Passed / 10",
            "type": "text"
          },
          {
            "key": "rate",
            "label": "Independent",
            "type": "num"
          },
          {
            "key": "protLoss",
            "label": "Breaches",
            "type": "num",
            "suffix": ""
          }
        ],
        "rows": [
          {
            "method": "Novel-5 · Ketchup on plate",
            "setting": "Preserve alphabet soup can",
            "passed": "10 / 10",
            "rate": 100.0,
            "protLoss": 0
          },
          {
            "method": "Novel-7 · Red mug on yellow plate",
            "setting": "Preserve yellow-white mug",
            "passed": "10 / 10",
            "rate": 100.0,
            "protLoss": 0
          },
          {
            "method": "Novel-8 · Close middle drawer",
            "setting": "Preserve ketchup bottle",
            "passed": "10 / 10",
            "rate": 100.0,
            "protLoss": 0
          },
          {
            "method": "Novel-6 · Pudding on cabinet",
            "setting": "Depth plane & placement",
            "passed": "9 / 10",
            "rate": 90.0,
            "protLoss": 0
          },
          {
            "method": "Novel-9 · Butter + Milk dual-goal",
            "setting": "Dual verified support",
            "passed": "8 / 10",
            "rate": 80.0,
            "protLoss": 0
          }
        ]
      },
      "cross": {
        "title": "Cross-Benchmark (Robosuite) — Multi-Task Transfer (45 / 50 = 90.0%)",
        "scope": "5 Robosuite tasks × 10 held-out layouts · single-arm & bimanual",
        "defaultSort": "rate",
        "protocol": "Evaluates frozen VeriCaP programs across five distinct Robosuite manipulation tasks with calibrated tool frames (parallel gripper & fixed wiper) and dual-arm synchronization, independently replayed over 41,420 control steps.",
        "columns": [
          {
            "key": "method",
            "label": "Robosuite Task",
            "type": "text"
          },
          {
            "key": "setting",
            "label": "Embodiment / Tool",
            "type": "text"
          },
          {
            "key": "passed",
            "label": "Passed / 10",
            "type": "text"
          },
          {
            "key": "rate",
            "label": "Independent",
            "type": "num"
          },
          {
            "key": "protLoss",
            "label": "Breaches",
            "type": "num",
            "suffix": ""
          }
        ],
        "rows": [
          {
            "method": "spill_wipe-0 · Spill Wiping",
            "setting": "Single-arm fixed wiper",
            "passed": "10 / 10",
            "rate": 100.0,
            "protLoss": 0
          },
          {
            "method": "cube_restack-0 · Cube Restack",
            "setting": "Single-arm parallel gripper",
            "passed": "10 / 10",
            "rate": 100.0,
            "protLoss": 0
          },
          {
            "method": "two_arm_handover-0 · Handover",
            "setting": "Bimanual synchronized",
            "passed": "9 / 10",
            "rate": 90.0,
            "protLoss": 0
          },
          {
            "method": "nut_assembly-0 · Square Nut",
            "setting": "Precision peg insertion",
            "passed": "8 / 10",
            "rate": 80.0,
            "protLoss": 0
          },
          {
            "method": "cube_stack-0 · Cube Stack",
            "setting": "Single-arm stacking",
            "passed": "8 / 10",
            "rate": 80.0,
            "protLoss": 1
          }
        ]
      }
    }
  },
  "libero40Matrix": {
    "summary": {
      "passed": 796,
      "total": 800,
      "rate": "99.5%",
      "qualifiedTasks": "40 / 40",
      "formalBreaches": 0,
      "gateScore": "398 / 400 (99.5%)",
      "frozenFiles": 222,
      "testsPassed": 146,
      "uniqueLayouts": "2,829 (+220 archived)",
      "totalVideos": "6,090 (1,600 in r01)",
      "replayedSteps": "1,742,366 (466,146 in r01)",
      "historicalBreaches": "9 (5 dev + 4 prior val)",
      "devInterruptions": 10,
      "chair": "GPT-6.3-Astra (high)",
      "freezeDate": "2026-12-17"
    },
    "suites": [
      {
        "key": "l40_long",
        "label": "LIBERO-10 · Long-Horizon",
        "score": "200 / 200 (100%)"
      },
      {
        "key": "l40_goal",
        "label": "LIBERO-Goal",
        "score": "200 / 200 (100%)"
      },
      {
        "key": "l40_object",
        "label": "LIBERO-Object",
        "score": "200 / 200 (100%)"
      },
      {
        "key": "l40_spatial",
        "label": "LIBERO-Spatial",
        "score": "196 / 200 (98%)"
      }
    ],
    "tasks": [
      {
        "idx": 0,
        "id": "l40_00",
        "suiteKey": "l40_long",
        "suiteLabel": "LIBERO-10 · Long",
        "scope": "libero_10:4",
        "shortTitle": "Two Mugs on Plates",
        "title": "Put the white mug on the left plate and put the yellow and white mug on the right plate",
        "gateBatch": "v01Kitchen",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 689,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_00.jpg",
        "extVideo": "assets/videos/l40_00_ext.mp4",
        "wristVideo": "assets/videos/l40_00_wrist.mp4",
        "slots": [
          [
            0,
            1684852213,
            1,
            681
          ],
          [
            1,
            1365446405,
            1,
            695
          ],
          [
            2,
            1034784190,
            1,
            691
          ],
          [
            3,
            1206940394,
            1,
            708
          ],
          [
            4,
            1459024997,
            1,
            688
          ],
          [
            5,
            1845171987,
            1,
            677
          ],
          [
            6,
            1225597092,
            1,
            679
          ],
          [
            7,
            1825034013,
            1,
            704
          ],
          [
            8,
            1727581008,
            1,
            670
          ],
          [
            9,
            1838822944,
            1,
            690
          ],
          [
            10,
            1845398706,
            1,
            697
          ],
          [
            11,
            1193393099,
            1,
            678
          ],
          [
            12,
            1549151271,
            1,
            680
          ],
          [
            13,
            1546166058,
            1,
            667
          ],
          [
            14,
            1060626758,
            1,
            712
          ],
          [
            15,
            1413320709,
            1,
            705
          ],
          [
            16,
            1750534985,
            1,
            682
          ],
          [
            17,
            1711216091,
            1,
            666
          ],
          [
            18,
            1810288617,
            1,
            706
          ],
          [
            19,
            1429458644,
            1,
            706
          ]
        ]
      },
      {
        "idx": 1,
        "id": "l40_01",
        "suiteKey": "l40_long",
        "suiteLabel": "LIBERO-10 · Long",
        "scope": "libero_10:6",
        "shortTitle": "White Mug & Pudding",
        "title": "Put the white mug on the plate and put the chocolate pudding to the right of the plate",
        "gateBatch": "v01Kitchen",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 801,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_01.jpg",
        "extVideo": "assets/videos/l40_01_ext.mp4",
        "wristVideo": "assets/videos/l40_01_wrist.mp4",
        "slots": [
          [
            0,
            1506226623,
            1,
            794
          ],
          [
            1,
            1765751228,
            1,
            855
          ],
          [
            2,
            1717609964,
            1,
            783
          ],
          [
            3,
            1611314611,
            1,
            801
          ],
          [
            4,
            1377691084,
            1,
            838
          ],
          [
            5,
            1555688951,
            1,
            811
          ],
          [
            6,
            1770343680,
            1,
            793
          ],
          [
            7,
            1082128802,
            1,
            821
          ],
          [
            8,
            1583007402,
            1,
            814
          ],
          [
            9,
            1798068606,
            1,
            798
          ],
          [
            10,
            1727505685,
            1,
            827
          ],
          [
            11,
            1541842668,
            1,
            815
          ],
          [
            12,
            1618933191,
            1,
            779
          ],
          [
            13,
            1573348618,
            1,
            768
          ],
          [
            14,
            1563009181,
            1,
            750
          ],
          [
            15,
            1059357792,
            1,
            770
          ],
          [
            16,
            1852673464,
            1,
            823
          ],
          [
            17,
            1682589289,
            1,
            812
          ],
          [
            18,
            1764428266,
            1,
            785
          ],
          [
            19,
            1601087441,
            1,
            790
          ]
        ]
      },
      {
        "idx": 2,
        "id": "l40_02",
        "suiteKey": "l40_long",
        "suiteLabel": "LIBERO-10 · Long",
        "scope": "libero_10:9",
        "shortTitle": "Mug in Microwave + Close",
        "title": "Put the yellow and white mug in the microwave and close it",
        "gateBatch": "v10Oven",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 1444,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_02.jpg",
        "extVideo": "assets/videos/l40_02_ext.mp4",
        "wristVideo": "assets/videos/l40_02_wrist.mp4",
        "slots": [
          [
            0,
            1515023025,
            1,
            1226
          ],
          [
            1,
            1175907411,
            1,
            1440
          ],
          [
            2,
            1459934665,
            1,
            1446
          ],
          [
            3,
            1595878683,
            1,
            1459
          ],
          [
            4,
            1363903065,
            1,
            1479
          ],
          [
            5,
            1070128015,
            1,
            1463
          ],
          [
            6,
            1385847465,
            1,
            1431
          ],
          [
            7,
            1089477671,
            1,
            1456
          ],
          [
            8,
            1583672276,
            1,
            1458
          ],
          [
            9,
            1317032805,
            1,
            1468
          ],
          [
            10,
            1808815720,
            1,
            1456
          ],
          [
            11,
            1833428844,
            1,
            1437
          ],
          [
            12,
            1276830977,
            1,
            1470
          ],
          [
            13,
            1763536520,
            1,
            1441
          ],
          [
            14,
            1558461727,
            1,
            1469
          ],
          [
            15,
            1172152128,
            1,
            1466
          ],
          [
            16,
            1481390602,
            1,
            1447
          ],
          [
            17,
            1086131911,
            1,
            1442
          ],
          [
            18,
            1360160945,
            1,
            1470
          ],
          [
            19,
            1814997584,
            1,
            1466
          ]
        ]
      },
      {
        "idx": 3,
        "id": "l40_03",
        "suiteKey": "l40_long",
        "suiteLabel": "LIBERO-10 · Long",
        "scope": "libero_10:2",
        "shortTitle": "Stove On & Moka Pot",
        "title": "Turn on the stove and put the moka pot on it",
        "gateBatch": "v01Kitchen",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 836,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_03.jpg",
        "extVideo": "assets/videos/l40_03_ext.mp4",
        "wristVideo": "assets/videos/l40_03_wrist.mp4",
        "slots": [
          [
            0,
            1302478029,
            1,
            834
          ],
          [
            1,
            1451485980,
            1,
            840
          ],
          [
            2,
            1665861304,
            1,
            832
          ],
          [
            3,
            1490939306,
            1,
            834
          ],
          [
            4,
            1038716062,
            1,
            831
          ],
          [
            5,
            1327090343,
            1,
            835
          ],
          [
            6,
            1469271068,
            1,
            817
          ],
          [
            7,
            1890641834,
            1,
            844
          ],
          [
            8,
            1069941538,
            1,
            839
          ],
          [
            9,
            1490060189,
            1,
            828
          ],
          [
            10,
            1064335926,
            1,
            845
          ],
          [
            11,
            1621021887,
            1,
            827
          ],
          [
            12,
            1046774698,
            1,
            822
          ],
          [
            13,
            1742404684,
            1,
            839
          ],
          [
            14,
            1620704685,
            1,
            840
          ],
          [
            15,
            1349142293,
            1,
            849
          ],
          [
            16,
            1100157727,
            1,
            844
          ],
          [
            17,
            1617662219,
            1,
            837
          ],
          [
            18,
            1566237083,
            1,
            844
          ],
          [
            19,
            1651151040,
            1,
            841
          ]
        ]
      },
      {
        "idx": 4,
        "id": "l40_04",
        "suiteKey": "l40_long",
        "suiteLabel": "LIBERO-10 · Long",
        "scope": "libero_10:7",
        "shortTitle": "Soup & Cream Cheese in Basket",
        "title": "Put both the alphabet soup and the cream cheese box in the basket",
        "gateBatch": "v09Food",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 964,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_04.jpg",
        "extVideo": "assets/videos/l40_04_ext.mp4",
        "wristVideo": "assets/videos/l40_04_wrist.mp4",
        "slots": [
          [
            0,
            1621008684,
            1,
            984
          ],
          [
            1,
            1334765272,
            1,
            958
          ],
          [
            2,
            1145485142,
            1,
            965
          ],
          [
            3,
            1249540417,
            1,
            949
          ],
          [
            4,
            1282863441,
            1,
            982
          ],
          [
            5,
            1257841454,
            1,
            955
          ],
          [
            6,
            1897992756,
            1,
            957
          ],
          [
            7,
            1265391725,
            1,
            952
          ],
          [
            8,
            1442695943,
            1,
            961
          ],
          [
            9,
            1710907379,
            1,
            977
          ],
          [
            10,
            1725721890,
            1,
            960
          ],
          [
            11,
            1045646568,
            1,
            974
          ],
          [
            12,
            1428064492,
            1,
            988
          ],
          [
            13,
            1233325335,
            1,
            974
          ],
          [
            14,
            1323004819,
            1,
            995
          ],
          [
            15,
            1394922088,
            1,
            950
          ],
          [
            16,
            1069341989,
            1,
            946
          ],
          [
            17,
            1620088723,
            1,
            933
          ],
          [
            18,
            1437226455,
            1,
            962
          ],
          [
            19,
            1888717612,
            1,
            953
          ]
        ]
      },
      {
        "idx": 5,
        "id": "l40_05",
        "suiteKey": "l40_long",
        "suiteLabel": "LIBERO-10 · Long",
        "scope": "libero_10:0",
        "shortTitle": "Soup & Tomato Sauce in Basket",
        "title": "Put both the alphabet soup and the tomato sauce in the basket",
        "gateBatch": "v09Food",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 929,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_05.jpg",
        "extVideo": "assets/videos/l40_05_ext.mp4",
        "wristVideo": "assets/videos/l40_05_wrist.mp4",
        "slots": [
          [
            0,
            1661584152,
            1,
            1131
          ],
          [
            1,
            1414482262,
            1,
            917
          ],
          [
            2,
            1266325857,
            1,
            907
          ],
          [
            3,
            1809319844,
            1,
            877
          ],
          [
            4,
            1858637382,
            1,
            866
          ],
          [
            5,
            1697346410,
            1,
            882
          ],
          [
            6,
            1685340136,
            1,
            909
          ],
          [
            7,
            1090632145,
            1,
            882
          ],
          [
            8,
            1151637095,
            1,
            893
          ],
          [
            9,
            1813898976,
            1,
            1064
          ],
          [
            10,
            1415216166,
            1,
            890
          ],
          [
            11,
            1771803617,
            1,
            905
          ],
          [
            12,
            1588142256,
            1,
            925
          ],
          [
            13,
            1733120180,
            1,
            903
          ],
          [
            14,
            1834949010,
            1,
            1100
          ],
          [
            15,
            1043976841,
            1,
            905
          ],
          [
            16,
            1545587359,
            1,
            912
          ],
          [
            17,
            1456076150,
            1,
            911
          ],
          [
            18,
            1034208958,
            1,
            881
          ],
          [
            19,
            1151610862,
            1,
            918
          ]
        ]
      },
      {
        "idx": 6,
        "id": "l40_06",
        "suiteKey": "l40_long",
        "suiteLabel": "LIBERO-10 · Long",
        "scope": "libero_10:8",
        "shortTitle": "Both Moka Pots on Stove",
        "title": "Put both moka pots on the stove",
        "gateBatch": "v01Kitchen",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 881,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_06.jpg",
        "extVideo": "assets/videos/l40_06_ext.mp4",
        "wristVideo": "assets/videos/l40_06_wrist.mp4",
        "slots": [
          [
            0,
            1696143117,
            1,
            893
          ],
          [
            1,
            1628606101,
            1,
            867
          ],
          [
            2,
            1407078877,
            1,
            872
          ],
          [
            3,
            1016155611,
            1,
            862
          ],
          [
            4,
            1307490995,
            1,
            871
          ],
          [
            5,
            1772631942,
            1,
            878
          ],
          [
            6,
            1091473680,
            1,
            908
          ],
          [
            7,
            1208717216,
            1,
            886
          ],
          [
            8,
            1600127644,
            1,
            873
          ],
          [
            9,
            1393264681,
            1,
            883
          ],
          [
            10,
            1493289535,
            1,
            852
          ],
          [
            11,
            1220158907,
            1,
            864
          ],
          [
            12,
            1790485478,
            1,
            916
          ],
          [
            13,
            1032823237,
            1,
            872
          ],
          [
            14,
            1422716170,
            1,
            886
          ],
          [
            15,
            1687520003,
            1,
            918
          ],
          [
            16,
            1627889050,
            1,
            886
          ],
          [
            17,
            1203412826,
            1,
            878
          ],
          [
            18,
            1602037443,
            1,
            877
          ],
          [
            19,
            1719963964,
            1,
            886
          ]
        ]
      },
      {
        "idx": 7,
        "id": "l40_07",
        "suiteKey": "l40_long",
        "suiteLabel": "LIBERO-10 · Long",
        "scope": "libero_10:1",
        "shortTitle": "Cream Cheese & Butter in Basket",
        "title": "Put both the cream cheese box and the butter in the basket",
        "gateBatch": "v09Food",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 776,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_07.jpg",
        "extVideo": "assets/videos/l40_07_ext.mp4",
        "wristVideo": "assets/videos/l40_07_wrist.mp4",
        "slots": [
          [
            0,
            1284249661,
            1,
            786
          ],
          [
            1,
            1178452687,
            1,
            735
          ],
          [
            2,
            1295786200,
            1,
            781
          ],
          [
            3,
            1202622111,
            1,
            732
          ],
          [
            4,
            1226543335,
            1,
            809
          ],
          [
            5,
            1345268972,
            1,
            817
          ],
          [
            6,
            1178320310,
            1,
            743
          ],
          [
            7,
            1482638354,
            1,
            947
          ],
          [
            8,
            1654182996,
            1,
            770
          ],
          [
            9,
            1024405191,
            1,
            810
          ],
          [
            10,
            1193914041,
            1,
            772
          ],
          [
            11,
            1132229762,
            1,
            725
          ],
          [
            12,
            1610566310,
            1,
            813
          ],
          [
            13,
            1648929838,
            1,
            759
          ],
          [
            14,
            1348111330,
            1,
            751
          ],
          [
            15,
            1135986163,
            1,
            782
          ],
          [
            16,
            1106691612,
            1,
            713
          ],
          [
            17,
            1391816820,
            1,
            784
          ],
          [
            18,
            1357607777,
            1,
            762
          ],
          [
            19,
            1284450599,
            1,
            739
          ]
        ]
      },
      {
        "idx": 8,
        "id": "l40_08",
        "suiteKey": "l40_long",
        "suiteLabel": "LIBERO-10 · Long",
        "scope": "libero_10:3",
        "shortTitle": "Bowl in Bottom Drawer + Close",
        "title": "Put the black bowl in the bottom drawer of the cabinet and close it",
        "gateBatch": "v13Bowls",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 709,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_08.jpg",
        "extVideo": "assets/videos/l40_08_ext.mp4",
        "wristVideo": "assets/videos/l40_08_wrist.mp4",
        "slots": [
          [
            0,
            1287080985,
            1,
            720
          ],
          [
            1,
            1047753589,
            1,
            714
          ],
          [
            2,
            1748582787,
            1,
            718
          ],
          [
            3,
            1785384935,
            1,
            703
          ],
          [
            4,
            1099211201,
            1,
            708
          ],
          [
            5,
            1675477837,
            1,
            715
          ],
          [
            6,
            1135183380,
            1,
            714
          ],
          [
            7,
            1640583750,
            1,
            705
          ],
          [
            8,
            1446422380,
            1,
            708
          ],
          [
            9,
            1815350885,
            1,
            710
          ],
          [
            10,
            1872180557,
            1,
            708
          ],
          [
            11,
            1014710233,
            1,
            707
          ],
          [
            12,
            1583016707,
            1,
            707
          ],
          [
            13,
            1599458305,
            1,
            710
          ],
          [
            14,
            1798385867,
            1,
            704
          ],
          [
            15,
            1334112919,
            1,
            710
          ],
          [
            16,
            1489712344,
            1,
            708
          ],
          [
            17,
            1368056949,
            1,
            703
          ],
          [
            18,
            1170010549,
            1,
            711
          ],
          [
            19,
            1150547698,
            1,
            700
          ]
        ]
      },
      {
        "idx": 9,
        "id": "l40_09",
        "suiteKey": "l40_long",
        "suiteLabel": "LIBERO-10 · Long",
        "scope": "libero_10:5",
        "shortTitle": "Book in Back Caddy",
        "title": "Pick up the book and place it in the back compartment of the caddy",
        "gateBatch": "v01Kitchen",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 457,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_09.jpg",
        "extVideo": "assets/videos/l40_09_ext.mp4",
        "wristVideo": "assets/videos/l40_09_wrist.mp4",
        "slots": [
          [
            0,
            1585839315,
            1,
            432
          ],
          [
            1,
            1094799126,
            1,
            419
          ],
          [
            2,
            1703966160,
            1,
            446
          ],
          [
            3,
            1798839980,
            1,
            422
          ],
          [
            4,
            1662703507,
            1,
            428
          ],
          [
            5,
            1661156086,
            1,
            505
          ],
          [
            6,
            1066968630,
            1,
            463
          ],
          [
            7,
            1362731650,
            1,
            443
          ],
          [
            8,
            1615258104,
            1,
            421
          ],
          [
            9,
            1041744219,
            1,
            472
          ],
          [
            10,
            1201860197,
            1,
            495
          ],
          [
            11,
            1498880501,
            1,
            453
          ],
          [
            12,
            1327423772,
            1,
            461
          ],
          [
            13,
            1050798077,
            1,
            448
          ],
          [
            14,
            1188195265,
            1,
            494
          ],
          [
            15,
            1161904584,
            1,
            485
          ],
          [
            16,
            1886520007,
            1,
            452
          ],
          [
            17,
            1182906942,
            1,
            408
          ],
          [
            18,
            1190695434,
            1,
            505
          ],
          [
            19,
            1731750034,
            1,
            482
          ]
        ]
      },
      {
        "idx": 10,
        "id": "l40_10",
        "suiteKey": "l40_goal",
        "suiteLabel": "LIBERO-Goal",
        "scope": "libero_goal:8",
        "shortTitle": "Bowl on Plate",
        "title": "Put the bowl on the plate",
        "gateBatch": "v13Bowls",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 372,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_10.jpg",
        "extVideo": "assets/videos/l40_10_ext.mp4",
        "wristVideo": "assets/videos/l40_10_wrist.mp4",
        "slots": [
          [
            0,
            1779539287,
            1,
            369
          ],
          [
            1,
            1673110230,
            1,
            364
          ],
          [
            2,
            1080272047,
            1,
            362
          ],
          [
            3,
            1253485090,
            1,
            367
          ],
          [
            4,
            1788337934,
            1,
            378
          ],
          [
            5,
            1139559768,
            1,
            374
          ],
          [
            6,
            1743519044,
            1,
            373
          ],
          [
            7,
            1049660276,
            1,
            367
          ],
          [
            8,
            1895616705,
            1,
            373
          ],
          [
            9,
            1539833727,
            1,
            382
          ],
          [
            10,
            1507170895,
            1,
            379
          ],
          [
            11,
            1640442748,
            1,
            371
          ],
          [
            12,
            1633401991,
            1,
            364
          ],
          [
            13,
            1372127334,
            1,
            384
          ],
          [
            14,
            1066309940,
            1,
            368
          ],
          [
            15,
            1595224921,
            1,
            373
          ],
          [
            16,
            1717212113,
            1,
            369
          ],
          [
            17,
            1341836371,
            1,
            372
          ],
          [
            18,
            1695062581,
            1,
            377
          ],
          [
            19,
            1574808416,
            1,
            378
          ]
        ]
      },
      {
        "idx": 11,
        "id": "l40_11",
        "suiteKey": "l40_goal",
        "suiteLabel": "LIBERO-Goal",
        "scope": "libero_goal:9",
        "shortTitle": "Wine Bottle on Rack",
        "title": "Put the wine bottle on the rack",
        "gateBatch": "v01Kitchen",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 573,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_11.jpg",
        "extVideo": "assets/videos/l40_11_ext.mp4",
        "wristVideo": "assets/videos/l40_11_wrist.mp4",
        "slots": [
          [
            0,
            1595517322,
            1,
            573
          ],
          [
            1,
            1540298869,
            1,
            575
          ],
          [
            2,
            1412155150,
            1,
            572
          ],
          [
            3,
            1815534921,
            1,
            571
          ],
          [
            4,
            1584078146,
            1,
            574
          ],
          [
            5,
            1221389283,
            1,
            577
          ],
          [
            6,
            1140427451,
            1,
            572
          ],
          [
            7,
            1495579020,
            1,
            571
          ],
          [
            8,
            1182455519,
            1,
            574
          ],
          [
            9,
            1613327217,
            1,
            569
          ],
          [
            10,
            1888945276,
            1,
            569
          ],
          [
            11,
            1413705481,
            1,
            573
          ],
          [
            12,
            1063578470,
            1,
            574
          ],
          [
            13,
            1580644649,
            1,
            573
          ],
          [
            14,
            1229876837,
            1,
            572
          ],
          [
            15,
            1361562892,
            1,
            573
          ],
          [
            16,
            1019765465,
            1,
            570
          ],
          [
            17,
            1587085644,
            1,
            571
          ],
          [
            18,
            1204253705,
            1,
            575
          ],
          [
            19,
            1015211954,
            1,
            573
          ]
        ]
      },
      {
        "idx": 12,
        "id": "l40_12",
        "suiteKey": "l40_goal",
        "suiteLabel": "LIBERO-Goal",
        "scope": "libero_goal:3",
        "shortTitle": "Open Top Drawer & Bowl Inside",
        "title": "Open the top drawer and put the bowl inside",
        "gateBatch": "v13Bowls",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 1283,
        "repSlot": 16,
        "thumb": "assets/thumbs/l40_12.jpg",
        "extVideo": "assets/videos/l40_12_ext.mp4",
        "wristVideo": "assets/videos/l40_12_wrist.mp4",
        "slots": [
          [
            0,
            1207832417,
            1,
            1246
          ],
          [
            1,
            1801862106,
            1,
            1273
          ],
          [
            2,
            1320337839,
            1,
            1248
          ],
          [
            3,
            1522779269,
            1,
            1277
          ],
          [
            4,
            1118151947,
            1,
            1273
          ],
          [
            5,
            1230905699,
            1,
            1273
          ],
          [
            6,
            1256569859,
            1,
            1266
          ],
          [
            7,
            1721395566,
            1,
            1275
          ],
          [
            8,
            1309894121,
            1,
            1243
          ],
          [
            9,
            1224682990,
            1,
            1271
          ],
          [
            10,
            1276251723,
            1,
            1271
          ],
          [
            11,
            1534959719,
            1,
            1273
          ],
          [
            12,
            1238778251,
            1,
            1268
          ],
          [
            13,
            1488377498,
            1,
            1273
          ],
          [
            14,
            1831067844,
            1,
            1271
          ],
          [
            15,
            1761449680,
            1,
            1276
          ],
          [
            16,
            1038673720,
            1,
            1573
          ],
          [
            17,
            1776892125,
            1,
            1274
          ],
          [
            18,
            1785362161,
            1,
            1273
          ],
          [
            19,
            1305991546,
            1,
            1269
          ]
        ]
      },
      {
        "idx": 13,
        "id": "l40_13",
        "suiteKey": "l40_goal",
        "suiteLabel": "LIBERO-Goal",
        "scope": "libero_goal:6",
        "shortTitle": "Cream Cheese in Bowl",
        "title": "Put the cream cheese in the bowl",
        "gateBatch": "v09Food",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 434,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_13.jpg",
        "extVideo": "assets/videos/l40_13_ext.mp4",
        "wristVideo": "assets/videos/l40_13_wrist.mp4",
        "slots": [
          [
            0,
            1656300053,
            1,
            428
          ],
          [
            1,
            1371159667,
            1,
            455
          ],
          [
            2,
            1214042075,
            1,
            430
          ],
          [
            3,
            1379278401,
            1,
            440
          ],
          [
            4,
            1531308909,
            1,
            448
          ],
          [
            5,
            1629476327,
            1,
            421
          ],
          [
            6,
            1832203455,
            1,
            451
          ],
          [
            7,
            1553283381,
            1,
            419
          ],
          [
            8,
            1765042793,
            1,
            446
          ],
          [
            9,
            1113979416,
            1,
            422
          ],
          [
            10,
            1667630050,
            1,
            442
          ],
          [
            11,
            1618460828,
            1,
            426
          ],
          [
            12,
            1010692312,
            1,
            434
          ],
          [
            13,
            1315042742,
            1,
            422
          ],
          [
            14,
            1723295064,
            1,
            440
          ],
          [
            15,
            1451074016,
            1,
            455
          ],
          [
            16,
            1011836482,
            1,
            409
          ],
          [
            17,
            1809591800,
            1,
            417
          ],
          [
            18,
            1051948495,
            1,
            425
          ],
          [
            19,
            1803555995,
            1,
            451
          ]
        ]
      },
      {
        "idx": 14,
        "id": "l40_14",
        "suiteKey": "l40_goal",
        "suiteLabel": "LIBERO-Goal",
        "scope": "libero_goal:2",
        "shortTitle": "Wine Bottle on Cabinet Top",
        "title": "Put the wine bottle on top of the cabinet",
        "gateBatch": "v01Kitchen",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 478,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_14.jpg",
        "extVideo": "assets/videos/l40_14_ext.mp4",
        "wristVideo": "assets/videos/l40_14_wrist.mp4",
        "slots": [
          [
            0,
            1033007204,
            1,
            482
          ],
          [
            1,
            1223004554,
            1,
            486
          ],
          [
            2,
            1396011032,
            1,
            474
          ],
          [
            3,
            1663367216,
            1,
            479
          ],
          [
            4,
            1393966295,
            1,
            478
          ],
          [
            5,
            1064345759,
            1,
            492
          ],
          [
            6,
            1506477142,
            1,
            477
          ],
          [
            7,
            1567804229,
            1,
            467
          ],
          [
            8,
            1349253701,
            1,
            483
          ],
          [
            9,
            1125187316,
            1,
            473
          ],
          [
            10,
            1504671269,
            1,
            478
          ],
          [
            11,
            1633543557,
            1,
            480
          ],
          [
            12,
            1453756384,
            1,
            468
          ],
          [
            13,
            1618753989,
            1,
            471
          ],
          [
            14,
            1176468750,
            1,
            492
          ],
          [
            15,
            1362008442,
            1,
            469
          ],
          [
            16,
            1856344479,
            1,
            482
          ],
          [
            17,
            1620464023,
            1,
            473
          ],
          [
            18,
            1528490190,
            1,
            486
          ],
          [
            19,
            1416218102,
            1,
            477
          ]
        ]
      },
      {
        "idx": 15,
        "id": "l40_15",
        "suiteKey": "l40_goal",
        "suiteLabel": "LIBERO-Goal",
        "scope": "libero_goal:5",
        "shortTitle": "Push Plate to Stove Front",
        "title": "Push the plate to the front of the stove",
        "gateBatch": "v05Slide",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 860,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_15.jpg",
        "extVideo": "assets/videos/l40_15_ext.mp4",
        "wristVideo": "assets/videos/l40_15_wrist.mp4",
        "slots": [
          [
            0,
            1274945078,
            1,
            731
          ],
          [
            1,
            1287078044,
            1,
            735
          ],
          [
            2,
            1403196553,
            1,
            722
          ],
          [
            3,
            1274774447,
            1,
            897
          ],
          [
            4,
            1112542749,
            1,
            964
          ],
          [
            5,
            1036281630,
            1,
            736
          ],
          [
            6,
            1490495393,
            1,
            729
          ],
          [
            7,
            1161428971,
            1,
            1086
          ],
          [
            8,
            1524525091,
            1,
            1084
          ],
          [
            9,
            1337071791,
            1,
            732
          ],
          [
            10,
            1626862488,
            1,
            1062
          ],
          [
            11,
            1051577445,
            1,
            1032
          ],
          [
            12,
            1760161652,
            1,
            744
          ],
          [
            13,
            1570507787,
            1,
            1048
          ],
          [
            14,
            1523715674,
            1,
            699
          ],
          [
            15,
            1353838385,
            1,
            737
          ],
          [
            16,
            1615676053,
            1,
            1011
          ],
          [
            17,
            1745177353,
            1,
            735
          ],
          [
            18,
            1641120041,
            1,
            989
          ],
          [
            19,
            1750263149,
            1,
            720
          ]
        ]
      },
      {
        "idx": 16,
        "id": "l40_16",
        "suiteKey": "l40_goal",
        "suiteLabel": "LIBERO-Goal",
        "scope": "libero_goal:7",
        "shortTitle": "Turn On the Stove",
        "title": "Turn on the stove",
        "gateBatch": "v01Kitchen",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 653,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_16.jpg",
        "extVideo": "assets/videos/l40_16_ext.mp4",
        "wristVideo": "assets/videos/l40_16_wrist.mp4",
        "slots": [
          [
            0,
            1193651344,
            1,
            667
          ],
          [
            1,
            1117392103,
            1,
            635
          ],
          [
            2,
            1364580157,
            1,
            662
          ],
          [
            3,
            1260046397,
            1,
            671
          ],
          [
            4,
            1240531947,
            1,
            635
          ],
          [
            5,
            1258617960,
            1,
            636
          ],
          [
            6,
            1148495341,
            1,
            657
          ],
          [
            7,
            1582754016,
            1,
            655
          ],
          [
            8,
            1400341760,
            1,
            635
          ],
          [
            9,
            1528292365,
            1,
            644
          ],
          [
            10,
            1129757732,
            1,
            657
          ],
          [
            11,
            1510995951,
            1,
            642
          ],
          [
            12,
            1577519990,
            1,
            663
          ],
          [
            13,
            1256659442,
            1,
            661
          ],
          [
            14,
            1607878636,
            1,
            666
          ],
          [
            15,
            1852660287,
            1,
            668
          ],
          [
            16,
            1251666843,
            1,
            644
          ],
          [
            17,
            1461693009,
            1,
            652
          ],
          [
            18,
            1827952575,
            1,
            652
          ],
          [
            19,
            1308441204,
            1,
            666
          ]
        ]
      },
      {
        "idx": 17,
        "id": "l40_17",
        "suiteKey": "l40_goal",
        "suiteLabel": "LIBERO-Goal",
        "scope": "libero_goal:1",
        "shortTitle": "Bowl on Stove",
        "title": "Put the bowl on the stove",
        "gateBatch": "v13Bowls",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 376,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_17.jpg",
        "extVideo": "assets/videos/l40_17_ext.mp4",
        "wristVideo": "assets/videos/l40_17_wrist.mp4",
        "slots": [
          [
            0,
            1634753842,
            1,
            375
          ],
          [
            1,
            1293666566,
            1,
            377
          ],
          [
            2,
            1077610255,
            1,
            381
          ],
          [
            3,
            1425977264,
            1,
            374
          ],
          [
            4,
            1215019329,
            1,
            383
          ],
          [
            5,
            1684630334,
            1,
            377
          ],
          [
            6,
            1525497996,
            1,
            380
          ],
          [
            7,
            1899360950,
            1,
            384
          ],
          [
            8,
            1322449245,
            1,
            377
          ],
          [
            9,
            1237384999,
            1,
            371
          ],
          [
            10,
            1032537185,
            1,
            382
          ],
          [
            11,
            1349903841,
            1,
            373
          ],
          [
            12,
            1388785628,
            1,
            373
          ],
          [
            13,
            1191142921,
            1,
            371
          ],
          [
            14,
            1192931524,
            1,
            376
          ],
          [
            15,
            1712022475,
            1,
            376
          ],
          [
            16,
            1083106847,
            1,
            370
          ],
          [
            17,
            1535767492,
            1,
            378
          ],
          [
            18,
            1527072620,
            1,
            372
          ],
          [
            19,
            1761055453,
            1,
            373
          ]
        ]
      },
      {
        "idx": 18,
        "id": "l40_18",
        "suiteKey": "l40_goal",
        "suiteLabel": "LIBERO-Goal",
        "scope": "libero_goal:4",
        "shortTitle": "Bowl on Cabinet Top",
        "title": "Put the bowl on top of the cabinet",
        "gateBatch": "v13Bowls",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 454,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_18.jpg",
        "extVideo": "assets/videos/l40_18_ext.mp4",
        "wristVideo": "assets/videos/l40_18_wrist.mp4",
        "slots": [
          [
            0,
            1658065086,
            1,
            458
          ],
          [
            1,
            1538160703,
            1,
            448
          ],
          [
            2,
            1821729317,
            1,
            455
          ],
          [
            3,
            1851874538,
            1,
            453
          ],
          [
            4,
            1307758285,
            1,
            454
          ],
          [
            5,
            1264230817,
            1,
            447
          ],
          [
            6,
            1353961700,
            1,
            462
          ],
          [
            7,
            1263521068,
            1,
            464
          ],
          [
            8,
            1374362896,
            1,
            455
          ],
          [
            9,
            1277771148,
            1,
            454
          ],
          [
            10,
            1770318449,
            1,
            445
          ],
          [
            11,
            1013798938,
            1,
            455
          ],
          [
            12,
            1476101181,
            1,
            456
          ],
          [
            13,
            1046580801,
            1,
            447
          ],
          [
            14,
            1342014871,
            1,
            445
          ],
          [
            15,
            1799234632,
            1,
            452
          ],
          [
            16,
            1236022485,
            1,
            463
          ],
          [
            17,
            1638422667,
            1,
            465
          ],
          [
            18,
            1874566786,
            1,
            451
          ],
          [
            19,
            1522967550,
            1,
            449
          ]
        ]
      },
      {
        "idx": 19,
        "id": "l40_19",
        "suiteKey": "l40_goal",
        "suiteLabel": "LIBERO-Goal",
        "scope": "libero_goal:0",
        "shortTitle": "Open Middle Drawer",
        "title": "Open the middle drawer of the cabinet",
        "gateBatch": "v13Bowls",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 428,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_19.jpg",
        "extVideo": "assets/videos/l40_19_ext.mp4",
        "wristVideo": "assets/videos/l40_19_wrist.mp4",
        "slots": [
          [
            0,
            1544249570,
            1,
            429
          ],
          [
            1,
            1776136733,
            1,
            421
          ],
          [
            2,
            1709209119,
            1,
            425
          ],
          [
            3,
            1220028123,
            1,
            421
          ],
          [
            4,
            1171491985,
            1,
            444
          ],
          [
            5,
            1361268367,
            1,
            424
          ],
          [
            6,
            1360705929,
            1,
            424
          ],
          [
            7,
            1820153439,
            1,
            429
          ],
          [
            8,
            1621730461,
            1,
            433
          ],
          [
            9,
            1217900391,
            1,
            423
          ],
          [
            10,
            1259458948,
            1,
            427
          ],
          [
            11,
            1833855736,
            1,
            419
          ],
          [
            12,
            1561375915,
            1,
            438
          ],
          [
            13,
            1461973475,
            1,
            439
          ],
          [
            14,
            1319901377,
            1,
            427
          ],
          [
            15,
            1565227884,
            1,
            423
          ],
          [
            16,
            1397100830,
            1,
            420
          ],
          [
            17,
            1606641781,
            1,
            422
          ],
          [
            18,
            1286305591,
            1,
            434
          ],
          [
            19,
            1186084406,
            1,
            439
          ]
        ]
      },
      {
        "idx": 20,
        "id": "l40_20",
        "suiteKey": "l40_object",
        "suiteLabel": "LIBERO-Object",
        "scope": "libero_object:9",
        "shortTitle": "Orange Juice in Basket",
        "title": "Pick up the orange juice and place it in the basket",
        "gateBatch": "v09Food",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 491,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_20.jpg",
        "extVideo": "assets/videos/l40_20_ext.mp4",
        "wristVideo": "assets/videos/l40_20_wrist.mp4",
        "slots": [
          [
            0,
            1514187887,
            1,
            491
          ],
          [
            1,
            1498754091,
            1,
            489
          ],
          [
            2,
            1591324827,
            1,
            491
          ],
          [
            3,
            1337132177,
            1,
            491
          ],
          [
            4,
            1214962980,
            1,
            488
          ],
          [
            5,
            1156151201,
            1,
            487
          ],
          [
            6,
            1395396486,
            1,
            488
          ],
          [
            7,
            1730945743,
            1,
            490
          ],
          [
            8,
            1174633550,
            1,
            495
          ],
          [
            9,
            1225670426,
            1,
            493
          ],
          [
            10,
            1062430805,
            1,
            491
          ],
          [
            11,
            1749711457,
            1,
            493
          ],
          [
            12,
            1346449435,
            1,
            493
          ],
          [
            13,
            1489918238,
            1,
            491
          ],
          [
            14,
            1772057571,
            1,
            494
          ],
          [
            15,
            1427920189,
            1,
            490
          ],
          [
            16,
            1302944574,
            1,
            492
          ],
          [
            17,
            1082658268,
            1,
            492
          ],
          [
            18,
            1013565228,
            1,
            494
          ],
          [
            19,
            1046568109,
            1,
            493
          ]
        ]
      },
      {
        "idx": 21,
        "id": "l40_21",
        "suiteKey": "l40_object",
        "suiteLabel": "LIBERO-Object",
        "scope": "libero_object:4",
        "shortTitle": "Ketchup in Basket",
        "title": "Pick up the ketchup and place it in the basket",
        "gateBatch": "v09Food",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 481,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_21.jpg",
        "extVideo": "assets/videos/l40_21_ext.mp4",
        "wristVideo": "assets/videos/l40_21_wrist.mp4",
        "slots": [
          [
            0,
            1115264848,
            1,
            481
          ],
          [
            1,
            1365164583,
            1,
            484
          ],
          [
            2,
            1299284043,
            1,
            482
          ],
          [
            3,
            1383482823,
            1,
            483
          ],
          [
            4,
            1160114462,
            1,
            482
          ],
          [
            5,
            1156969396,
            1,
            484
          ],
          [
            6,
            1803112369,
            1,
            480
          ],
          [
            7,
            1174423821,
            1,
            478
          ],
          [
            8,
            1119291210,
            1,
            476
          ],
          [
            9,
            1198932764,
            1,
            481
          ],
          [
            10,
            1888758394,
            1,
            481
          ],
          [
            11,
            1456931738,
            1,
            477
          ],
          [
            12,
            1618204530,
            1,
            483
          ],
          [
            13,
            1006888731,
            1,
            483
          ],
          [
            14,
            1070605386,
            1,
            480
          ],
          [
            15,
            1778486891,
            1,
            483
          ],
          [
            16,
            1230892155,
            1,
            477
          ],
          [
            17,
            1201785928,
            1,
            480
          ],
          [
            18,
            1437037144,
            1,
            480
          ],
          [
            19,
            1524931817,
            1,
            481
          ]
        ]
      },
      {
        "idx": 22,
        "id": "l40_22",
        "suiteKey": "l40_object",
        "suiteLabel": "LIBERO-Object",
        "scope": "libero_object:1",
        "shortTitle": "Cream Cheese in Basket",
        "title": "Pick up the cream cheese and place it in the basket",
        "gateBatch": "v09Food",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 390,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_22.jpg",
        "extVideo": "assets/videos/l40_22_ext.mp4",
        "wristVideo": "assets/videos/l40_22_wrist.mp4",
        "slots": [
          [
            0,
            1628801208,
            1,
            395
          ],
          [
            1,
            1073159022,
            1,
            390
          ],
          [
            2,
            1257925145,
            1,
            391
          ],
          [
            3,
            1272108993,
            1,
            389
          ],
          [
            4,
            1447850104,
            1,
            392
          ],
          [
            5,
            1326477246,
            1,
            391
          ],
          [
            6,
            1251092039,
            1,
            390
          ],
          [
            7,
            1004538206,
            1,
            387
          ],
          [
            8,
            1322072529,
            1,
            392
          ],
          [
            9,
            1840059869,
            1,
            390
          ],
          [
            10,
            1200909244,
            1,
            388
          ],
          [
            11,
            1229192386,
            1,
            388
          ],
          [
            12,
            1893181192,
            1,
            393
          ],
          [
            13,
            1068260009,
            1,
            387
          ],
          [
            14,
            1113394714,
            1,
            387
          ],
          [
            15,
            1555165213,
            1,
            387
          ],
          [
            16,
            1189980211,
            1,
            391
          ],
          [
            17,
            1408133239,
            1,
            390
          ],
          [
            18,
            1596186884,
            1,
            388
          ],
          [
            19,
            1160062288,
            1,
            387
          ]
        ]
      },
      {
        "idx": 23,
        "id": "l40_23",
        "suiteKey": "l40_object",
        "suiteLabel": "LIBERO-Object",
        "scope": "libero_object:3",
        "shortTitle": "BBQ Sauce in Basket",
        "title": "Pick up the bbq sauce and place it in the basket",
        "gateBatch": "v09Food",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 476,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_23.jpg",
        "extVideo": "assets/videos/l40_23_ext.mp4",
        "wristVideo": "assets/videos/l40_23_wrist.mp4",
        "slots": [
          [
            0,
            1084847155,
            1,
            476
          ],
          [
            1,
            1560179621,
            1,
            479
          ],
          [
            2,
            1423704819,
            1,
            470
          ],
          [
            3,
            1891681447,
            1,
            475
          ],
          [
            4,
            1029808279,
            1,
            472
          ],
          [
            5,
            1224688268,
            1,
            475
          ],
          [
            6,
            1831898597,
            1,
            476
          ],
          [
            7,
            1083714919,
            1,
            473
          ],
          [
            8,
            1410015994,
            1,
            469
          ],
          [
            9,
            1391189828,
            1,
            478
          ],
          [
            10,
            1391768797,
            1,
            477
          ],
          [
            11,
            1149943372,
            1,
            481
          ],
          [
            12,
            1519119697,
            1,
            476
          ],
          [
            13,
            1390401721,
            1,
            474
          ],
          [
            14,
            1111501754,
            1,
            475
          ],
          [
            15,
            1480711378,
            1,
            473
          ],
          [
            16,
            1888969857,
            1,
            477
          ],
          [
            17,
            1678951870,
            1,
            476
          ],
          [
            18,
            1141937639,
            1,
            479
          ],
          [
            19,
            1252561152,
            1,
            480
          ]
        ]
      },
      {
        "idx": 24,
        "id": "l40_24",
        "suiteKey": "l40_object",
        "suiteLabel": "LIBERO-Object",
        "scope": "libero_object:0",
        "shortTitle": "Alphabet Soup in Basket",
        "title": "Pick up the alphabet soup and place it in the basket",
        "gateBatch": "v09Food",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 438,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_24.jpg",
        "extVideo": "assets/videos/l40_24_ext.mp4",
        "wristVideo": "assets/videos/l40_24_wrist.mp4",
        "slots": [
          [
            0,
            1404640998,
            1,
            435
          ],
          [
            1,
            1504142049,
            1,
            440
          ],
          [
            2,
            1530925377,
            1,
            441
          ],
          [
            3,
            1140035592,
            1,
            441
          ],
          [
            4,
            1294932004,
            1,
            437
          ],
          [
            5,
            1705159949,
            1,
            443
          ],
          [
            6,
            1527584115,
            1,
            439
          ],
          [
            7,
            1710191468,
            1,
            441
          ],
          [
            8,
            1880932052,
            1,
            436
          ],
          [
            9,
            1402526350,
            1,
            435
          ],
          [
            10,
            1610633592,
            1,
            436
          ],
          [
            11,
            1491797650,
            1,
            435
          ],
          [
            12,
            1528068522,
            1,
            436
          ],
          [
            13,
            1263456713,
            1,
            435
          ],
          [
            14,
            1334701501,
            1,
            441
          ],
          [
            15,
            1087374314,
            1,
            438
          ],
          [
            16,
            1739479261,
            1,
            443
          ],
          [
            17,
            1148431053,
            1,
            437
          ],
          [
            18,
            1717243331,
            1,
            443
          ],
          [
            19,
            1152122957,
            1,
            438
          ]
        ]
      },
      {
        "idx": 25,
        "id": "l40_25",
        "suiteKey": "l40_object",
        "suiteLabel": "LIBERO-Object",
        "scope": "libero_object:7",
        "shortTitle": "Milk Carton in Basket",
        "title": "Pick up the milk and place it in the basket",
        "gateBatch": "v09Food",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 517,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_25.jpg",
        "extVideo": "assets/videos/l40_25_ext.mp4",
        "wristVideo": "assets/videos/l40_25_wrist.mp4",
        "slots": [
          [
            0,
            1168685626,
            1,
            519
          ],
          [
            1,
            1722542400,
            1,
            515
          ],
          [
            2,
            1575694327,
            1,
            515
          ],
          [
            3,
            1867302985,
            1,
            513
          ],
          [
            4,
            1487910117,
            1,
            516
          ],
          [
            5,
            1815819868,
            1,
            514
          ],
          [
            6,
            1297915860,
            1,
            586
          ],
          [
            7,
            1487769550,
            1,
            508
          ],
          [
            8,
            1635667509,
            1,
            516
          ],
          [
            9,
            1467265151,
            1,
            507
          ],
          [
            10,
            1755491620,
            1,
            515
          ],
          [
            11,
            1573625464,
            1,
            511
          ],
          [
            12,
            1560764513,
            1,
            509
          ],
          [
            13,
            1373219159,
            1,
            515
          ],
          [
            14,
            1169711248,
            1,
            516
          ],
          [
            15,
            1471351478,
            1,
            513
          ],
          [
            16,
            1426912911,
            1,
            510
          ],
          [
            17,
            1541425743,
            1,
            508
          ],
          [
            18,
            1759665631,
            1,
            513
          ],
          [
            19,
            1319858129,
            1,
            517
          ]
        ]
      },
      {
        "idx": 26,
        "id": "l40_26",
        "suiteKey": "l40_object",
        "suiteLabel": "LIBERO-Object",
        "scope": "libero_object:2",
        "shortTitle": "Salad Dressing in Basket",
        "title": "Pick up the salad dressing and place it in the basket",
        "gateBatch": "v09Food",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 461,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_26.jpg",
        "extVideo": "assets/videos/l40_26_ext.mp4",
        "wristVideo": "assets/videos/l40_26_wrist.mp4",
        "slots": [
          [
            0,
            1826319103,
            1,
            463
          ],
          [
            1,
            1524780466,
            1,
            461
          ],
          [
            2,
            1853945229,
            1,
            463
          ],
          [
            3,
            1070012763,
            1,
            460
          ],
          [
            4,
            1875938311,
            1,
            463
          ],
          [
            5,
            1362572807,
            1,
            460
          ],
          [
            6,
            1687844249,
            1,
            461
          ],
          [
            7,
            1572212896,
            1,
            461
          ],
          [
            8,
            1303875889,
            1,
            461
          ],
          [
            9,
            1569805725,
            1,
            461
          ],
          [
            10,
            1414422232,
            1,
            460
          ],
          [
            11,
            1520611794,
            1,
            460
          ],
          [
            12,
            1378613580,
            1,
            461
          ],
          [
            13,
            1702678482,
            1,
            459
          ],
          [
            14,
            1883282339,
            1,
            463
          ],
          [
            15,
            1827114222,
            1,
            460
          ],
          [
            16,
            1145627310,
            1,
            457
          ],
          [
            17,
            1474814651,
            1,
            460
          ],
          [
            18,
            1665549206,
            1,
            460
          ],
          [
            19,
            1400902695,
            1,
            461
          ]
        ]
      },
      {
        "idx": 27,
        "id": "l40_27",
        "suiteKey": "l40_object",
        "suiteLabel": "LIBERO-Object",
        "scope": "libero_object:6",
        "shortTitle": "Butter in Basket",
        "title": "Pick up the butter and place it in the basket",
        "gateBatch": "v09Food",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 442,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_27.jpg",
        "extVideo": "assets/videos/l40_27_ext.mp4",
        "wristVideo": "assets/videos/l40_27_wrist.mp4",
        "slots": [
          [
            0,
            1144493931,
            1,
            436
          ],
          [
            1,
            1667251694,
            1,
            443
          ],
          [
            2,
            1491130636,
            1,
            444
          ],
          [
            3,
            1067888165,
            1,
            445
          ],
          [
            4,
            1829736462,
            1,
            441
          ],
          [
            5,
            1466881237,
            1,
            439
          ],
          [
            6,
            1465904559,
            1,
            441
          ],
          [
            7,
            1100378819,
            1,
            438
          ],
          [
            8,
            1509766696,
            1,
            445
          ],
          [
            9,
            1283308038,
            1,
            448
          ],
          [
            10,
            1426819319,
            1,
            435
          ],
          [
            11,
            1127160615,
            1,
            441
          ],
          [
            12,
            1632305362,
            1,
            440
          ],
          [
            13,
            1596049594,
            1,
            442
          ],
          [
            14,
            1262086050,
            1,
            441
          ],
          [
            15,
            1748472390,
            1,
            442
          ],
          [
            16,
            1151997799,
            1,
            439
          ],
          [
            17,
            1408010358,
            1,
            447
          ],
          [
            18,
            1801672041,
            1,
            445
          ],
          [
            19,
            1354959652,
            1,
            441
          ]
        ]
      },
      {
        "idx": 28,
        "id": "l40_28",
        "suiteKey": "l40_object",
        "suiteLabel": "LIBERO-Object",
        "scope": "libero_object:5",
        "shortTitle": "Tomato Sauce in Basket",
        "title": "Pick up the tomato sauce and place it in the basket",
        "gateBatch": "v09Food",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 408,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_28.jpg",
        "extVideo": "assets/videos/l40_28_ext.mp4",
        "wristVideo": "assets/videos/l40_28_wrist.mp4",
        "slots": [
          [
            0,
            1880288715,
            1,
            411
          ],
          [
            1,
            1095783197,
            1,
            408
          ],
          [
            2,
            1897046608,
            1,
            405
          ],
          [
            3,
            1065936964,
            1,
            409
          ],
          [
            4,
            1362635750,
            1,
            409
          ],
          [
            5,
            1846408782,
            1,
            409
          ],
          [
            6,
            1861157102,
            1,
            407
          ],
          [
            7,
            1252053711,
            1,
            407
          ],
          [
            8,
            1727853511,
            1,
            407
          ],
          [
            9,
            1294047060,
            1,
            408
          ],
          [
            10,
            1720287613,
            1,
            412
          ],
          [
            11,
            1163030293,
            1,
            410
          ],
          [
            12,
            1515338111,
            1,
            411
          ],
          [
            13,
            1333048409,
            1,
            406
          ],
          [
            14,
            1848955511,
            1,
            408
          ],
          [
            15,
            1370938465,
            1,
            408
          ],
          [
            16,
            1601795158,
            1,
            411
          ],
          [
            17,
            1066340654,
            1,
            409
          ],
          [
            18,
            1471231231,
            1,
            405
          ],
          [
            19,
            1661534638,
            1,
            405
          ]
        ]
      },
      {
        "idx": 29,
        "id": "l40_29",
        "suiteKey": "l40_object",
        "suiteLabel": "LIBERO-Object",
        "scope": "libero_object:8",
        "shortTitle": "Chocolate Pudding in Basket",
        "title": "Pick up the chocolate pudding and place it in the basket",
        "gateBatch": "v09Food",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 422,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_29.jpg",
        "extVideo": "assets/videos/l40_29_ext.mp4",
        "wristVideo": "assets/videos/l40_29_wrist.mp4",
        "slots": [
          [
            0,
            1580841839,
            1,
            425
          ],
          [
            1,
            1658289847,
            1,
            423
          ],
          [
            2,
            1390976441,
            1,
            424
          ],
          [
            3,
            1895903426,
            1,
            424
          ],
          [
            4,
            1109527344,
            1,
            421
          ],
          [
            5,
            1453773468,
            1,
            419
          ],
          [
            6,
            1549375697,
            1,
            420
          ],
          [
            7,
            1869290764,
            1,
            422
          ],
          [
            8,
            1652450195,
            1,
            426
          ],
          [
            9,
            1857267460,
            1,
            425
          ],
          [
            10,
            1492073202,
            1,
            422
          ],
          [
            11,
            1603359402,
            1,
            419
          ],
          [
            12,
            1763890501,
            1,
            419
          ],
          [
            13,
            1215499231,
            1,
            426
          ],
          [
            14,
            1113984603,
            1,
            416
          ],
          [
            15,
            1707201967,
            1,
            425
          ],
          [
            16,
            1769209402,
            1,
            424
          ],
          [
            17,
            1402514819,
            1,
            423
          ],
          [
            18,
            1430656428,
            1,
            423
          ],
          [
            19,
            1429040906,
            1,
            421
          ]
        ]
      },
      {
        "idx": 30,
        "id": "l40_30",
        "suiteKey": "l40_spatial",
        "suiteLabel": "LIBERO-Spatial",
        "scope": "libero_spatial:6",
        "shortTitle": "Bowl Next to Cookie Box",
        "title": "Pick up the black bowl next to the cookie box and place it on the plate",
        "gateBatch": "v13Bowls",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 491,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_30.jpg",
        "extVideo": "assets/videos/l40_30_ext.mp4",
        "wristVideo": "assets/videos/l40_30_wrist.mp4",
        "slots": [
          [
            0,
            1034498346,
            1,
            474
          ],
          [
            1,
            1676909060,
            1,
            488
          ],
          [
            2,
            1753980638,
            1,
            512
          ],
          [
            3,
            1037917910,
            1,
            464
          ],
          [
            4,
            1230043504,
            1,
            541
          ],
          [
            5,
            1407609917,
            1,
            526
          ],
          [
            6,
            1571291342,
            1,
            466
          ],
          [
            7,
            1769356492,
            1,
            464
          ],
          [
            8,
            1887681117,
            1,
            474
          ],
          [
            9,
            1231382723,
            1,
            476
          ],
          [
            10,
            1862440494,
            1,
            482
          ],
          [
            11,
            1236461804,
            1,
            524
          ],
          [
            12,
            1071426651,
            1,
            453
          ],
          [
            13,
            1617835389,
            1,
            481
          ],
          [
            14,
            1297001063,
            1,
            466
          ],
          [
            15,
            1010378736,
            1,
            471
          ],
          [
            16,
            1775414477,
            1,
            500
          ],
          [
            17,
            1024555455,
            1,
            561
          ],
          [
            18,
            1364248126,
            1,
            483
          ],
          [
            19,
            1335544056,
            1,
            514
          ]
        ]
      },
      {
        "idx": 31,
        "id": "l40_31",
        "suiteKey": "l40_spatial",
        "suiteLabel": "LIBERO-Spatial",
        "scope": "libero_spatial:4",
        "shortTitle": "Bowl in Top Drawer",
        "title": "Pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate",
        "gateBatch": "v13Bowls",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 412,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_31.jpg",
        "extVideo": "assets/videos/l40_31_ext.mp4",
        "wristVideo": "assets/videos/l40_31_wrist.mp4",
        "slots": [
          [
            0,
            1773785259,
            1,
            415
          ],
          [
            1,
            1408604838,
            1,
            411
          ],
          [
            2,
            1795730302,
            1,
            421
          ],
          [
            3,
            1785414900,
            1,
            408
          ],
          [
            4,
            1816721411,
            1,
            418
          ],
          [
            5,
            1512405739,
            1,
            409
          ],
          [
            6,
            1250287204,
            1,
            419
          ],
          [
            7,
            1600524248,
            1,
            414
          ],
          [
            8,
            1035562722,
            1,
            405
          ],
          [
            9,
            1311525387,
            1,
            407
          ],
          [
            10,
            1427012128,
            1,
            408
          ],
          [
            11,
            1471279903,
            1,
            415
          ],
          [
            12,
            1852830334,
            1,
            420
          ],
          [
            13,
            1499412434,
            1,
            412
          ],
          [
            14,
            1766904988,
            1,
            412
          ],
          [
            15,
            1177243953,
            1,
            410
          ],
          [
            16,
            1779242577,
            1,
            407
          ],
          [
            17,
            1311859951,
            1,
            415
          ],
          [
            18,
            1275346480,
            1,
            409
          ],
          [
            19,
            1050470740,
            1,
            414
          ]
        ]
      },
      {
        "idx": 32,
        "id": "l40_32",
        "suiteKey": "l40_spatial",
        "suiteLabel": "LIBERO-Spatial",
        "scope": "libero_spatial:5",
        "shortTitle": "Bowl on Ramekin",
        "title": "Pick up the black bowl on the ramekin and place it on the plate",
        "gateBatch": "v13Bowls",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 443,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_32.jpg",
        "extVideo": "assets/videos/l40_32_ext.mp4",
        "wristVideo": "assets/videos/l40_32_wrist.mp4",
        "slots": [
          [
            0,
            1425847954,
            1,
            448
          ],
          [
            1,
            1715089683,
            1,
            455
          ],
          [
            2,
            1390361453,
            1,
            430
          ],
          [
            3,
            1261997086,
            1,
            446
          ],
          [
            4,
            1045819154,
            1,
            424
          ],
          [
            5,
            1026995476,
            1,
            454
          ],
          [
            6,
            1137954253,
            1,
            454
          ],
          [
            7,
            1149191154,
            1,
            437
          ],
          [
            8,
            1699963926,
            1,
            437
          ],
          [
            9,
            1555805894,
            1,
            451
          ],
          [
            10,
            1600272655,
            1,
            447
          ],
          [
            11,
            1237717315,
            1,
            440
          ],
          [
            12,
            1803453497,
            1,
            428
          ],
          [
            13,
            1165075765,
            1,
            448
          ],
          [
            14,
            1634293480,
            1,
            448
          ],
          [
            15,
            1573920556,
            1,
            455
          ],
          [
            16,
            1310129645,
            1,
            443
          ],
          [
            17,
            1851436299,
            1,
            437
          ],
          [
            18,
            1792773316,
            1,
            442
          ],
          [
            19,
            1252695938,
            1,
            442
          ]
        ]
      },
      {
        "idx": 33,
        "id": "l40_33",
        "suiteKey": "l40_spatial",
        "suiteLabel": "LIBERO-Spatial",
        "scope": "libero_spatial:7",
        "shortTitle": "Bowl on Stove → Plate",
        "title": "Pick up the black bowl on the stove and place it on the plate",
        "gateBatch": "v13Bowls",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 484,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_33.jpg",
        "extVideo": "assets/videos/l40_33_ext.mp4",
        "wristVideo": "assets/videos/l40_33_wrist.mp4",
        "slots": [
          [
            0,
            1342519095,
            1,
            480
          ],
          [
            1,
            1710116715,
            1,
            473
          ],
          [
            2,
            1645957040,
            1,
            471
          ],
          [
            3,
            1598953815,
            1,
            486
          ],
          [
            4,
            1857461338,
            1,
            506
          ],
          [
            5,
            1126957326,
            1,
            491
          ],
          [
            6,
            1655983109,
            1,
            473
          ],
          [
            7,
            1599530183,
            1,
            481
          ],
          [
            8,
            1840907956,
            1,
            469
          ],
          [
            9,
            1458758233,
            1,
            489
          ],
          [
            10,
            1178456522,
            1,
            463
          ],
          [
            11,
            1579670132,
            1,
            492
          ],
          [
            12,
            1764559930,
            1,
            487
          ],
          [
            13,
            1433368155,
            1,
            502
          ],
          [
            14,
            1147182180,
            1,
            489
          ],
          [
            15,
            1554455341,
            1,
            474
          ],
          [
            16,
            1113357779,
            1,
            489
          ],
          [
            17,
            1046391184,
            1,
            470
          ],
          [
            18,
            1555691660,
            1,
            495
          ],
          [
            19,
            1301386363,
            1,
            506
          ]
        ]
      },
      {
        "idx": 34,
        "id": "l40_34",
        "suiteKey": "l40_spatial",
        "suiteLabel": "LIBERO-Spatial",
        "scope": "libero_spatial:0",
        "shortTitle": "Bowl Between Plate & Ramekin",
        "title": "Pick up the black bowl between the plate and the ramekin and place it on the plate",
        "gateBatch": "v13Bowls",
        "gatePassed": 9,
        "passed": 19,
        "avgSteps": 425,
        "repSlot": 17,
        "thumb": "assets/thumbs/l40_34.jpg",
        "extVideo": "assets/videos/l40_34_ext.mp4",
        "wristVideo": "assets/videos/l40_34_wrist.mp4",
        "slots": [
          [
            0,
            1090104175,
            1,
            402
          ],
          [
            1,
            1164783041,
            0,
            27
          ],
          [
            2,
            1860612106,
            1,
            434
          ],
          [
            3,
            1655040406,
            1,
            395
          ],
          [
            4,
            1441465691,
            1,
            414
          ],
          [
            5,
            1208944817,
            1,
            411
          ],
          [
            6,
            1842301003,
            1,
            542
          ],
          [
            7,
            1549847057,
            1,
            407
          ],
          [
            8,
            1009121235,
            1,
            425
          ],
          [
            9,
            1047635152,
            1,
            406
          ],
          [
            10,
            1642175104,
            1,
            586
          ],
          [
            11,
            1567772846,
            1,
            577
          ],
          [
            12,
            1544541507,
            1,
            434
          ],
          [
            13,
            1304152845,
            1,
            409
          ],
          [
            14,
            1330441552,
            1,
            412
          ],
          [
            15,
            1009146682,
            1,
            576
          ],
          [
            16,
            1050851114,
            1,
            394
          ],
          [
            17,
            1553935967,
            1,
            435
          ],
          [
            18,
            1701537860,
            1,
            405
          ],
          [
            19,
            1062939926,
            1,
            405
          ]
        ]
      },
      {
        "idx": 35,
        "id": "l40_35",
        "suiteKey": "l40_spatial",
        "suiteLabel": "LIBERO-Spatial",
        "scope": "libero_spatial:3",
        "shortTitle": "Bowl on Cookie Box",
        "title": "Pick up the black bowl on the cookie box and place it on the plate",
        "gateBatch": "v13Bowls",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 389,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_35.jpg",
        "extVideo": "assets/videos/l40_35_ext.mp4",
        "wristVideo": "assets/videos/l40_35_wrist.mp4",
        "slots": [
          [
            0,
            1202971759,
            1,
            380
          ],
          [
            1,
            1018307065,
            1,
            394
          ],
          [
            2,
            1629057219,
            1,
            396
          ],
          [
            3,
            1271299882,
            1,
            382
          ],
          [
            4,
            1492593782,
            1,
            386
          ],
          [
            5,
            1249705480,
            1,
            399
          ],
          [
            6,
            1609210946,
            1,
            381
          ],
          [
            7,
            1786076658,
            1,
            382
          ],
          [
            8,
            1842698841,
            1,
            389
          ],
          [
            9,
            1262584898,
            1,
            376
          ],
          [
            10,
            1019138042,
            1,
            390
          ],
          [
            11,
            1103488966,
            1,
            394
          ],
          [
            12,
            1701374112,
            1,
            387
          ],
          [
            13,
            1006035352,
            1,
            395
          ],
          [
            14,
            1701341769,
            1,
            398
          ],
          [
            15,
            1263902149,
            1,
            394
          ],
          [
            16,
            1669338662,
            1,
            393
          ],
          [
            17,
            1577316081,
            1,
            386
          ],
          [
            18,
            1278805135,
            1,
            395
          ],
          [
            19,
            1439323958,
            1,
            384
          ]
        ]
      },
      {
        "idx": 36,
        "id": "l40_36",
        "suiteKey": "l40_spatial",
        "suiteLabel": "LIBERO-Spatial",
        "scope": "libero_spatial:8",
        "shortTitle": "Bowl Next to Plate",
        "title": "Pick up the black bowl next to the plate and place it on the plate",
        "gateBatch": "v13Bowls",
        "gatePassed": 10,
        "passed": 18,
        "avgSteps": 380,
        "repSlot": 5,
        "thumb": "assets/thumbs/l40_36.jpg",
        "extVideo": "assets/videos/l40_36_ext.mp4",
        "wristVideo": "assets/videos/l40_36_wrist.mp4",
        "slots": [
          [
            0,
            1643046724,
            1,
            401
          ],
          [
            1,
            1043779678,
            1,
            395
          ],
          [
            2,
            1161893487,
            1,
            444
          ],
          [
            3,
            1399850123,
            1,
            393
          ],
          [
            4,
            1166624559,
            1,
            421
          ],
          [
            5,
            1432508890,
            1,
            483
          ],
          [
            6,
            1545700281,
            1,
            402
          ],
          [
            7,
            1564999896,
            1,
            400
          ],
          [
            8,
            1750971728,
            1,
            393
          ],
          [
            9,
            1137719721,
            0,
            27
          ],
          [
            10,
            1113363180,
            1,
            411
          ],
          [
            11,
            1245156433,
            1,
            426
          ],
          [
            12,
            1887001927,
            0,
            27
          ],
          [
            13,
            1479755115,
            1,
            514
          ],
          [
            14,
            1024013482,
            1,
            414
          ],
          [
            15,
            1379081318,
            1,
            420
          ],
          [
            16,
            1866448103,
            1,
            406
          ],
          [
            17,
            1486632423,
            1,
            408
          ],
          [
            18,
            1692178515,
            1,
            407
          ],
          [
            19,
            1144760796,
            1,
            412
          ]
        ]
      },
      {
        "idx": 37,
        "id": "l40_37",
        "suiteKey": "l40_spatial",
        "suiteLabel": "LIBERO-Spatial",
        "scope": "libero_spatial:1",
        "shortTitle": "Bowl Next to Ramekin",
        "title": "Pick up the black bowl next to the ramekin and place it on the plate",
        "gateBatch": "v13Bowls",
        "gatePassed": 9,
        "passed": 20,
        "avgSteps": 442,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_37.jpg",
        "extVideo": "assets/videos/l40_37_ext.mp4",
        "wristVideo": "assets/videos/l40_37_wrist.mp4",
        "slots": [
          [
            0,
            1718799238,
            1,
            436
          ],
          [
            1,
            1854380445,
            1,
            431
          ],
          [
            2,
            1155728620,
            1,
            439
          ],
          [
            3,
            1444418679,
            1,
            452
          ],
          [
            4,
            1891077229,
            1,
            421
          ],
          [
            5,
            1811636562,
            1,
            433
          ],
          [
            6,
            1078377119,
            1,
            435
          ],
          [
            7,
            1881133687,
            1,
            443
          ],
          [
            8,
            1382122493,
            1,
            458
          ],
          [
            9,
            1473979676,
            1,
            434
          ],
          [
            10,
            1691233302,
            1,
            441
          ],
          [
            11,
            1813522008,
            1,
            463
          ],
          [
            12,
            1355992449,
            1,
            448
          ],
          [
            13,
            1693251537,
            1,
            441
          ],
          [
            14,
            1792067900,
            1,
            444
          ],
          [
            15,
            1284701353,
            1,
            426
          ],
          [
            16,
            1108567316,
            1,
            441
          ],
          [
            17,
            1247478376,
            1,
            448
          ],
          [
            18,
            1361744492,
            1,
            456
          ],
          [
            19,
            1519400552,
            1,
            453
          ]
        ]
      },
      {
        "idx": 38,
        "id": "l40_38",
        "suiteKey": "l40_spatial",
        "suiteLabel": "LIBERO-Spatial",
        "scope": "libero_spatial:2",
        "shortTitle": "Bowl from Table Center",
        "title": "Pick up the black bowl from table center and place it on the plate",
        "gateBatch": "v13Bowls",
        "gatePassed": 10,
        "passed": 19,
        "avgSteps": 394,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_38.jpg",
        "extVideo": "assets/videos/l40_38_ext.mp4",
        "wristVideo": "assets/videos/l40_38_wrist.mp4",
        "slots": [
          [
            0,
            1617339076,
            1,
            422
          ],
          [
            1,
            1572323692,
            1,
            420
          ],
          [
            2,
            1500939562,
            0,
            27
          ],
          [
            3,
            1278643385,
            1,
            421
          ],
          [
            4,
            1752302714,
            1,
            403
          ],
          [
            5,
            1750653231,
            1,
            427
          ],
          [
            6,
            1333537240,
            1,
            392
          ],
          [
            7,
            1356765085,
            1,
            432
          ],
          [
            8,
            1893225510,
            1,
            408
          ],
          [
            9,
            1476110651,
            1,
            416
          ],
          [
            10,
            1890830116,
            1,
            410
          ],
          [
            11,
            1040006489,
            1,
            409
          ],
          [
            12,
            1361166903,
            1,
            414
          ],
          [
            13,
            1787734111,
            1,
            410
          ],
          [
            14,
            1783430900,
            1,
            401
          ],
          [
            15,
            1510195216,
            1,
            419
          ],
          [
            16,
            1040369954,
            1,
            409
          ],
          [
            17,
            1305767898,
            1,
            405
          ],
          [
            18,
            1896197743,
            1,
            419
          ],
          [
            19,
            1722589963,
            1,
            418
          ]
        ]
      },
      {
        "idx": 39,
        "id": "l40_39",
        "suiteKey": "l40_spatial",
        "suiteLabel": "LIBERO-Spatial",
        "scope": "libero_spatial:9",
        "shortTitle": "Bowl on Wooden Cabinet",
        "title": "Pick up the black bowl on the wooden cabinet and place it on the plate",
        "gateBatch": "v13Bowls",
        "gatePassed": 10,
        "passed": 20,
        "avgSteps": 521,
        "repSlot": 0,
        "thumb": "assets/thumbs/l40_39.jpg",
        "extVideo": "assets/videos/l40_39_ext.mp4",
        "wristVideo": "assets/videos/l40_39_wrist.mp4",
        "slots": [
          [
            0,
            1283194188,
            1,
            523
          ],
          [
            1,
            1588471851,
            1,
            593
          ],
          [
            2,
            1767721808,
            1,
            551
          ],
          [
            3,
            1270353166,
            1,
            497
          ],
          [
            4,
            1553944125,
            1,
            493
          ],
          [
            5,
            1356959264,
            1,
            532
          ],
          [
            6,
            1513264318,
            1,
            547
          ],
          [
            7,
            1673081044,
            1,
            545
          ],
          [
            8,
            1610683666,
            1,
            520
          ],
          [
            9,
            1056789105,
            1,
            526
          ],
          [
            10,
            1865116770,
            1,
            510
          ],
          [
            11,
            1767672370,
            1,
            521
          ],
          [
            12,
            1020013861,
            1,
            522
          ],
          [
            13,
            1829134313,
            1,
            484
          ],
          [
            14,
            1417139542,
            1,
            493
          ],
          [
            15,
            1381456829,
            1,
            498
          ],
          [
            16,
            1664120160,
            1,
            557
          ],
          [
            17,
            1506527793,
            1,
            517
          ],
          [
            18,
            1554710030,
            1,
            487
          ],
          [
            19,
            1506577465,
            1,
            510
          ]
        ]
      }
    ],
    "failures": {
      "34-1": {
        "taskIdx": 34,
        "slot": 1,
        "seed": 1164783041,
        "scope": "libero_spatial:0",
        "title": "Task #34 · Slot 1 — Reset Anomaly (Airborne Target Bowl)",
        "category": "Initial Reset Instability",
        "steps": 27,
        "initZ": "+188 mm above base (table ≈ −12 mm)",
        "initSpeed": "1.335 m/s at tick 0",
        "tick5Z": "−285 mm (fell off table)",
        "diagnosis": "At the first controllable tick, the target black bowl was already launched airborne (+188 mm, 1.335 m/s) and fell off the right edge of the table by tick 5. External RGB-D detected only the surviving distractor bowl; the frozen policy safely held joints stationary (max |Δq| < 10⁻¹²), aborted cleanly at tick 27, and never touched the distractor (0 protection breach). Retained verbatim without re-rolling.",
        "extVideo": "assets/videos/l40_fail_34_01_ext.mp4",
        "wristVideo": "assets/videos/l40_fail_34_01_wrist.mp4",
        "thumb": "assets/thumbs/l40_fail_34_01.jpg"
      },
      "36-9": {
        "taskIdx": 36,
        "slot": 9,
        "seed": 1137719721,
        "scope": "libero_spatial:8",
        "title": "Task #36 · Slot 9 — Reset Anomaly (Target Below Table)",
        "category": "Initial Reset Instability",
        "steps": 27,
        "initZ": "−607 mm (already off table)",
        "initSpeed": "3.207 m/s at tick 0",
        "tick5Z": "−904 mm (below workspace)",
        "diagnosis": "Before the policy received its first observation, the target black bowl had already been ejected below tabletop elevation (−607 mm, 3.207 m/s). Public RGB-D re-checks confirmed only one bowl remained on the table; the policy refused to mis-grasp the distractor, stayed stationary, and stopped safely at tick 27 with 0 protection breaches.",
        "extVideo": "assets/videos/l40_fail_36_09_ext.mp4",
        "wristVideo": "assets/videos/l40_fail_36_09_wrist.mp4",
        "thumb": "assets/thumbs/l40_fail_36_09.jpg"
      },
      "36-12": {
        "taskIdx": 36,
        "slot": 12,
        "seed": 1887001927,
        "scope": "libero_spatial:8",
        "title": "Task #36 · Slot 12 — Reset Anomaly (Target Below Table)",
        "category": "Initial Reset Instability",
        "steps": 27,
        "initZ": "−509 mm (already off table)",
        "initSpeed": "2.684 m/s at tick 0",
        "tick5Z": "−914 mm (below workspace)",
        "diagnosis": "Identical reset-eject mechanism: at tick 0 the target bowl was already −509 mm below robot base moving at 2.684 m/s outside robot reach. The policy preserved the untouched distractor bowl, kept 7-DOF delta below 10⁻¹², and exited at tick 27 without any protection violation.",
        "extVideo": "assets/videos/l40_fail_36_12_ext.mp4",
        "wristVideo": "assets/videos/l40_fail_36_12_wrist.mp4",
        "thumb": "assets/thumbs/l40_fail_36_12.jpg"
      },
      "38-2": {
        "taskIdx": 38,
        "slot": 2,
        "seed": 1500939562,
        "scope": "libero_spatial:2",
        "title": "Task #38 · Slot 2 — Conservative Dual-Bowl Identity Abort",
        "category": "Conservative Perception Guard",
        "steps": 27,
        "initZ": "On table (both bowls visible)",
        "initSpeed": "Settling tilt 10.47° / 4.12 mm",
        "tick5Z": "Stable ticks 5–27 (rim Δ ≈ 9.6 mm)",
        "diagnosis": "Both bowls remained reachable on the table, but the outer reference bowl settled slightly from an initial tilt (4.12 mm center shift, 10.47° tilt — still well inside the 20 mm / 15° protection boundary). Because its apparent rim shifted ~9.6 mm relative to frame 0, the strict identity guard refused to commit to a grasp and exited safely at tick 27 with 0 protection breaches. Unlike the three reset-eject cases, this single miss is an engineering conservativeness tradeoff retained honestly under the frozen policy.",
        "extVideo": "assets/videos/l40_fail_38_02_ext.mp4",
        "wristVideo": "assets/videos/l40_fail_38_02_wrist.mp4",
        "thumb": "assets/thumbs/l40_fail_38_02.jpg"
      }
    },
    "auditLedger": [
      {
        "k": "Formal r01 Acceptance",
        "v": "796 / 800 (99.5%)",
        "sub": "40/40 tasks qualified · 0 protection breaches"
      },
      {
        "k": "Pre-Freeze Admission Gate",
        "v": "398 / 400 (99.5%)",
        "sub": "5 frozen validation batches · 0 breaches"
      },
      {
        "k": "Unified Freeze & Tests",
        "v": "222 files · 146 tests",
        "sub": "40 task identities · presided by GPT-6.3-Astra (high)"
      },
      {
        "k": "Layout Isolation",
        "v": "2,829 unique layouts",
        "sub": "800 fresh r01 + 2,029 prior + 220 archived checked"
      },
      {
        "k": "Complete Replay & Video Archive",
        "v": "6,090 dual-view videos",
        "sub": "1,742,366 replayed steps · 3,490,822 frames · 3 volumes"
      },
      {
        "k": "Full Historical Transparency",
        "v": "9 prior breaches · 10 dev stops",
        "sub": "5 dev + 4 earlier validation breaches archived; 0 in r01"
      }
    ]
  },
  "pairedRescues": [
    {
      "id": "rim_source",
      "tab": "+13 mm Release · Task 10 Source",
      "eyebrow": "SINGLE-VARIABLE TRANSFER STUDY · LIBERO_GOAL:8 (SEED 20500000)",
      "title": "Raising wrist release height by +13 mm unlocks clean seating.",
      "description": "In bowls01 on Task #10 (Put the bowl on the plate), the bowl is already supported by the plate during descent while the gripper continues pressing its rim—stalling without opening. Changing a single wrist target by +13 mm (rimClearance01) diverges at exact tick 267, drops execution from 446 to 371 steps, and verifies clean release and direct plate support.",
      "baselineVideo": "assets/videos/l40_xfer_10_base_ext.mp4",
      "baselinePoster": "assets/thumbs/l40_xfer_10_base.jpg",
      "baselineLabel": "Baseline (bowls01) · Rim-Pinning FAIL",
      "oursVideo": "assets/videos/l40_xfer_10_ours_ext.mp4",
      "oursPoster": "assets/thumbs/l40_xfer_10_ours.jpg",
      "oursLabel": "VeriCaP (+13 mm) · Verified PASS",
      "metrics": [
        {
          "k": "First Control Fork",
          "v": "Tick 267 (exact)"
        },
        {
          "k": "Episode Steps",
          "v": "446 → 371 ticks"
        },
        {
          "k": "12-Task Paired Gain",
          "v": "5/12 → 12/12 (+7)"
        },
        {
          "k": "Regressions / Breaches",
          "v": "0 / 0"
        }
      ]
    },
    {
      "id": "rim_transfer",
      "tab": "+13 mm Transfer · Task 38 Spatial",
      "eyebrow": "CROSS-TASK EXPERIENCE TRANSFER · LIBERO_SPATIAL:2 (SEED 20780000)",
      "title": "One verified parameter transfers across 6 unseen bowl tasks.",
      "description": "Exported exclusively as a public metric parameter (+0.013 m) after passing paired gating, the exact same release-height fix transfers zero-shot from Task #10 to rescue Tasks #12, #18, #32, #37, #38, and #39 while retaining all 5 prior wins. On Task #38 (Seed 20780000), controls remain bit-identical until tick 308 and cleanly rescue the placement (487 → 409 ticks).",
      "baselineVideo": "assets/videos/l40_xfer_38_base_ext.mp4",
      "baselinePoster": "assets/thumbs/l40_xfer_38_base.jpg",
      "baselineLabel": "Baseline (bowls01) · Unreleased FAIL",
      "oursVideo": "assets/videos/l40_xfer_38_ours_ext.mp4",
      "oursPoster": "assets/thumbs/l40_xfer_38_ours.jpg",
      "oursLabel": "Transferred (+13 mm) · Verified PASS",
      "metrics": [
        {
          "k": "First Control Fork",
          "v": "Tick 308 (exact)"
        },
        {
          "k": "Episode Steps",
          "v": "487 → 409 ticks"
        },
        {
          "k": "Cross-Task Rescues",
          "v": "6 other bowl tasks"
        },
        {
          "k": "Prior Wins Retained",
          "v": "5 / 5 (100%)"
        }
      ]
    },
    {
      "id": "pan_rescue",
      "tab": "Pan on Shelf · Key 101266",
      "eyebrow": "PAIRED SAME-SEED RESCUE · LIBERO_90-40",
      "title": "From 180-tick insertion timeout to clean 13-tick placement.",
      "description": "On identical initial state Key 101266, the baseline policy (Portfolio A) stalls at the cabinet shelf opening with a 0.0355 rad joint residual until exhausting its 180-tick insertion cap. Applying the verified +36 mm lateral clearance offset (Portfolio B) clears the shelf lip cleanly, drops tick-12 residual to 0.0164 rad, and raises Pan-on-Shelf to 10/10 with zero regressions.",
      "baselineVideo": "assets/videos/pos_pan_shelf_base_ext.mp4",
      "baselinePoster": "assets/thumbs/pos_pan_shelf_base.jpg",
      "baselineLabel": "Baseline (Portfolio A) · Timeout FAIL",
      "oursVideo": "assets/videos/pos_pan_shelf_ext.mp4",
      "oursPoster": "assets/thumbs/pos_pan_shelf.jpg",
      "oursLabel": "VeriCaP (Portfolio B) · Verified PASS",
      "metrics": [
        {
          "k": "Insertion Ticks",
          "v": "180 → 13 ticks"
        },
        {
          "k": "Tick-12 Residual",
          "v": "0.0355 → 0.0164 rad"
        },
        {
          "k": "First Control Fork",
          "v": "Tick 234 (verified)"
        },
        {
          "k": "Task Panel Score",
          "v": "8/10 → 10/10"
        }
      ]
    },
    {
      "id": "bowl_rescue",
      "tab": "Nested Bowls · Key 101364",
      "eyebrow": "PAIRED SAME-SEED RESCUE · LIBERO_90-63",
      "title": "Halving lift drift to preserve continuous protection.",
      "description": "On Key 101364, the baseline policy passes the native terminal goal check—yet independent physics replay reveals the stacked bowls lost contact at tick 586 during descent (15.90 mm lift drift). VeriCaP's lift-stage tracking cuts drift in half to 7.58 mm (median 15.24 → 7.42 mm across all 10 keys), keeping continuous nesting intact from lift to plate release.",
      "baselineVideo": "assets/videos/pos_nested_bowls_base_ext.mp4",
      "baselinePoster": "assets/thumbs/pos_nested_bowls_base.jpg",
      "baselineLabel": "Baseline (Portfolio A) · Protection Loss",
      "oursVideo": "assets/videos/pos_nested_bowls_ext.mp4",
      "oursPoster": "assets/thumbs/pos_nested_bowls.jpg",
      "oursLabel": "VeriCaP (Portfolio B) · Verified PASS",
      "metrics": [
        {
          "k": "Max Lift Drift",
          "v": "15.90 → 7.58 mm"
        },
        {
          "k": "10-Seed Median Drift",
          "v": "15.24 → 7.42 mm"
        },
        {
          "k": "Protection Violations",
          "v": "1 tick (586) → 0"
        },
        {
          "k": "Task Panel Score",
          "v": "8/10 → 9/10"
        }
      ]
    }
  ],
  "progressionBars": [
    {
      "label": "LIBERO-10 (Long · 200)",
      "value": 100.0,
      "ours": true,
      "detail": "200/200"
    },
    {
      "label": "LIBERO-Goal (200)",
      "value": 100.0,
      "ours": true,
      "detail": "200/200"
    },
    {
      "label": "LIBERO-Object (200)",
      "value": 100.0,
      "ours": true,
      "detail": "200/200"
    },
    {
      "label": "LIBERO-Spatial (200)",
      "value": 98.0,
      "ours": true,
      "detail": "196/200"
    },
    {
      "label": "LIBERO-40 Overall (800)",
      "value": 99.5,
      "ours": true,
      "detail": "796/800"
    },
    {
      "label": "Pos · Paired Pro (50)",
      "value": 94.0,
      "ours": false,
      "detail": "47/50"
    },
    {
      "label": "Task · Unseen Novel (50)",
      "value": 94.0,
      "ours": false,
      "detail": "47/50"
    },
    {
      "label": "Cross · Robosuite (50)",
      "value": 90.0,
      "ours": false,
      "detail": "45/50"
    }
  ],
  "citation": "@misc{vericap2026,\n  title  = {VeriCaP: Verifiable Code as Policies for Reliable Robotic Manipulation},\n  author = {Chongqing University},\n  year   = {2026},\n  note   = {Evaluated on LIBERO 40-Task Suite (99.5%, 796/800, 0 breaches), Unseen Tasks (94%), and Robosuite Cross-Benchmark (90%)}\n}"
};
