#!/usr/bin/env bash
# First real-LLM run of the summary tree (summarizer prompt summary-v1.0 is untried). Needs LITELLM_API_KEY / LITELLM_API_BASE in .env.
# Models come from config/default.yaml (mimo-2.6-flash for both roles). Dev split only; about 70 LLM calls at least, tool rounds on top.
#
# Dev windows are stored sorted by class (normal first), so `first=N` is all normal and `last=N` all abnormal. The scopes below are
# fixed id lists drawn with eval.accuracy's sampler (seed 0), in source order, so the groups mix pure-normal, mixed and pure-abnormal.
set -euo pipefail
cd "$(dirname "$0")/.."

BGL=5c3fac4a-e14f-44ac-aadc-63ad22d7bc46,da751bf7-0c24-4ab3-a7ad-609946ce7921,e264ac6b-c4a5-4043-a68d-144f55dc0267,63e28701-7ace-42bb-89fc-a8488a0a78c8,e3fcffa4-62a9-472d-a0f8-71d4c28fd3be,578b077d-b4fa-4d58-b39e-cb98107d7a53,db652caf-7070-4c05-a9e0-fefaff6355c8,c8467b07-8910-4cfa-9ed6-cd080441a3e9,2bb20801-9ed5-4eb0-b991-5a24076eb920,70df7a64-1e02-40ab-8357-0c640735472a,0dbb5b3e-abfb-4f49-8348-3f26f64ae334,14115b64-38c0-4191-9297-f95ffea858b7,aa36916c-653a-4416-8400-4e085274760b,6481d87b-01a1-4a9b-ac92-2214f03ada10,5eaddfad-8e70-4367-901a-d8ed957fca7a,87c8c6c7-0bc0-4113-980a-2aec6e3c1ef7,3d30da0a-4555-41cb-8bb9-522703c64470,02bea6f8-2636-4624-97eb-e92c192212d9,bd4e2de7-46fd-4052-8a1d-9b0d530d550b,e004bb3b-662d-4176-82d8-045270fdccb0,a95aefb5-850f-4f9f-8afd-3d68adaa9e41,e35a38f8-53b4-4b1f-81e5-2801503a450b,a19baeae-5828-4ec7-b82d-5dc1b4a97ee9,9a06f8ad-71bc-4d43-8c86-86d0b01f695a,8dfd04ca-8b75-4b35-ace6-2942574ead5a
TBIRD=a64ec422-bf79-49d0-a34f-59a4c378edff,79e63a56-f22a-404c-aab3-8224e73bb454,288131d8-d765-4bba-8eb5-17cead9430fa,9184cdaa-e1aa-4bb8-897a-743bf64c7f8d,aa7743bd-cda8-44a0-bd54-ba71125e2613,e1476ed1-6791-4331-af80-e0cdaa87785c,c393b60c-b2df-4cdf-a621-df90a0835a69,3d290e75-e348-446c-b964-7ba2b1268912,78998488-e4e1-4322-9d6c-b9847fbe2b6d,0717e975-38df-461b-ab26-928c5639c20f,57238c97-e3c7-442b-b148-3d9f9ec0080f,7a21d016-8dd9-4ab3-acc7-f6fa31c42be9,32a048ae-f3e4-48bb-8b02-3a55abd0c343,0d7d60e8-8d5e-4acb-9a58-c5134d5a756d,0ae1805f-8472-4748-bf40-0948672f9e4a,0d1784f4-92f4-4669-9249-36a30f508f42,cf23d91f-87a8-4ce5-8400-e0222476c60b,c210df3d-d701-47ee-a44c-a7243e50728f,857ef736-95e7-4f10-999e-f4181ea48ac0,064fbd58-892d-42a3-ba2b-2a379bc769e7

# The agent version is pinned: `default` is classify-v0.2 (no tools), which is not what the tree is meant to run on.
run() { uv run python -m mt_agent.cli "$@"; }
AGENT="--prompt-version agent-v1.2"

# A. BGL, 25 windows (15 normal, 10 abnormal), default fan-in 5: 25 leaves, 5 parents, 1 top (two levels), 31 calls at least.
run evaluate --source bgl --scope "ids=$BGL" --fan-in 5 $AGENT
run show --depth 2 --full

# B. The same windows with fan-in 3: leaves come from the cache, only parents are new. 25 = 8 groups of 3 + 1 lone node, so it
#    exercises three levels and the carried-up lone node. About 12 calls.
run evaluate --source bgl --scope "ids=$BGL" --fan-in 3 $AGENT
run show --depth 3

# C. Thunderbird, 20 windows (17 normal, 3 abnormal), fan-in 5: an abnormal child buried among normal ones must make its parent
#    abnormal. 20 leaves + 4 parents + 1 top, 25 calls at least.
run evaluate --source thunderbird --scope "ids=$TBIRD" --fan-in 5 $AGENT
run show --depth 2 --full

run trees
