# Custom Game-Object Training

GameVision ships with generic, COCO-pretrained YOLO weights by default
(e.g. `yolov8n.pt`). Those weights recognize COCO's 80 everyday-object
classes (`person`, `car`, `sports ball`, ...) -- **they do not know what an
"enemy" or a "powerup" is.** For reliable, game-specific detection you need
to fine-tune on your own annotated gameplay footage.

## Why this isn't automated

Anthropic/GameVision cannot download copyrighted gameplay footage on your
behalf, and cannot fabricate labeled training data. This directory provides
the *infrastructure* (dataset schema, training entrypoint, device handling)
so that once you have annotated data, training is a single command. Getting
that data is a manual step you drive.

## Workflow

1. **Collect footage.** Record your own gameplay sessions (screen capture),
   or use footage you have explicit rights to use for training.
2. **Sample frames.** Extract a representative set of frames spanning
   different game states (menu, active play, various enemy counts, etc.).
   A few hundred well-varied frames is a reasonable starting point; a few
   thousand is better for production-grade accuracy.
3. **Annotate.** Use a tool like [CVAT](https://www.cvat.ai/),
   [Label Studio](https://labelstud.io/), or [Roboflow](https://roboflow.com/)
   to draw bounding boxes for each class defined in `configs/game_config.yaml`,
   then export in YOLO format (`images/`, `labels/` directory pairs with
   `.txt` label files).
4. **Point `training/dataset.yaml`** at your exported dataset directory and
   make sure the `names:` mapping matches your annotation class order.
5. **Train:**

   ```bash
   python training/train.py \
       --data training/dataset.yaml \
       --model yolov8n.pt \
       --epochs 50
   ```

6. **Swap in the new weights:** copy the resulting
   `training/runs/gamevision_custom/weights/best.pt` into `models/`, and
   point `configs/game_config.yaml`'s `detection.model_path` (or `--model`)
   at it.

## Expectations

- Training quality depends entirely on annotation quality and coverage.
  GameVision does not claim any accuracy numbers for a custom model until
  they are measured against a held-out labeled validation set (see
  `analytics.metrics.evaluate_against_ground_truth`).
- Class imbalance (e.g. far more "player" frames than "powerup" frames) is
  common in gameplay footage and will bias a small model; consider
  oversampling rare classes or using class-weighted loss if this becomes a
  problem for your data.
