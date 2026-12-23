# Inkling Mini grid navigation

The `shortest_grid_route` tool enables a fixed, supervised output adapter for a single pictured grid. The application selects the tool explicitly. Inkling then checks the original public route prompt and a PNG with the grid renderer’s exact pixels. The model sees the prompt and image, generates a free-form response with its native decoder, and stops on its own end token or the configured limit. General requests use the released parent. The trusted tool name is supplied separately from the user’s text.

The selected rank-8 adapter was fit on 959 prefixes from 260 training layouts. The checkpoint’s SHA-256 is `019540b026a0058833b7aefb1a5bd6f9c04ca15a7fed0c133a1aad4e6d523319`. [Training and checkpoint lineage](../../results/inkling-mini-navigation-original-refit-20261208/fit.json)

## Run one request

Use the pinned Inkling Mini inference environment and one B300. The command below uses the native parent and adapter locations on the shared artifact mount. Supply an original rendered grid in `board.png`. Omitting `--prompt` for this tool selects the public grid-task instruction.

```sh
python -m archlab.evaluation.inkling_request \
  --parent /mnt/oss/models/Inkling-2-Mini \
  --adapter /mnt/oss/evergreen/arch/checkpoints/inkling-mini-navigation-original-refit-20261208/original/adapter.safetensors \
  --adapter-sha256 019540b026a0058833b7aefb1a5bd6f9c04ca15a7fed0c133a1aad4e6d523319 \
  --tool shortest_grid_route --image board.png --max-new-tokens 512
```

The JSON output includes the submitted content, all generated token IDs, the native stop flag, and the applied adapter digest. A null digest identifies a released-parent response. For a general request, supply `--prompt` and omit `--tool`. The recorded CLI witness emitted `UR` plus its stop token for a grid and used the released model to produce the correct 55-token action on a previously regressing workplace request. [Grid witness](../../results/inkling-mini-navigation-retention-20261209/witness/nav.result.json) · [Workplace witness](../../results/inkling-mini-navigation-retention-20261209/witness/office.result.json)

## Measured whole-route success

| Native policy | Pilot greedy, 36 boards | Pilot sampled, 288 draws | Fresh confirmation greedy, 36 boards |
| --- | ---: | ---: | ---: |
| Released Mini | 0 | Unmeasured | 0 |
| Fixed supervised head, selected tool | 3 | 23 | 8 |
| GRPO from fixed, seed 1101 | 6 | 23 | Unmeasured |
| GRPO from fixed, seed 1102 | 5 | 27 | Unmeasured |

The fresh fixed-head comparison used 12 previously unseen wall families at each minimum path length of two, three and four moves. The fixed head solved 5, 1 and 2 respectively, with zero length-truncated responses. The released parent solved zero at each distance and hit the response cap four times. Neither arm received a route planner, action mask, wall metadata or per-case routing signal. The fixed head passed the predeclared opt-in gate. The GRPO pilot required replicated sampled gains from both seeds and stopped before long training. [Fixed confirmation](../../results/inkling-mini-navigation-fixed-confirmation-20261209/confirmation.json) · [Matched GRPO navigation pilot](../../results/inkling-mini-navigation-scoped-grpo-20261209/primary-navigation.json)

When invoked outside its input contract, the fixed head and both RL heads reproduced every released-parent token and native stop flag on 14 fresh simulated workplace requests and eight fresh, locally authored Lean exercises. The parent solved all 22. These checks measure retention on the tested requests. [Off-tool token and verifier audit](../../results/inkling-mini-navigation-retention-20261209/retention.json)

The immutable run archive includes the signed native source, both CLI witnesses, per-case output IDs and digests, the confirmation panel, and the full retention cases. Its contents were read back from OSS and checked against the individual source files. [Archive and model digests](../../results/inkling-mini-navigation-fixed-confirmation-20261209/publication.json)

## Coexistence with the workplace tool

The separate workplace pilot exercised the maintained two-adapter inference entry. Its fixed head and both learned workplace checkpoints matched the preexisting deployment on every token, stop flag and verifier result across 21 requests each. Six explicitly selected grid requests used the existing navigation head. Fifteen ordinary or mismatched requests used the released model. Across these controls the reference solved 8/8 original Lean exercises, the historical workplace regression, and 0/12 fresh grid requests. [Cross-tool retention](../../results/inkling-mini-workplace-wave-20261209/retention.json)

On the workplace pilot’s own 36 held-out situations, both RL seeds and the frozen control solved 35/36 greedily and 138/144 sampled actions. All sampled responses terminated. The recorded decision kept the workplace checkpoints experimental and closed the gated extension. The separate training-only image intervention found that the released parent correctly changed its answer to the new pictured mailbox and executed the whole action on both renderings of 14/14 ordinary situations. [Matched workplace pilot](../../results/inkling-mini-workplace-wave-20261209/primary-workplace.json) · [Paired image replay](../../results/inkling-mini-workplace-wave-20261209/train-image-replay.json) · [Wave terminal](../../results/inkling-mini-workplace-wave-20261209/events/wave-terminal.json)
