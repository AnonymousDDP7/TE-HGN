from pathlib import Path
from datetime import datetime
import torch
import pprint
import argparse
import csv
import nomenclature
from utils import load_args, load_model
torch.multiprocessing.set_sharing_strategy("file_system")
import os
import torch.nn as nn

def count_parameters(model: nn.Module) -> dict:
    """
    Count model parameters broken down by layer type.
    
    Returns:
        dict: Contains total parameters and breakdown by layer type
    """
    total_params = 0
    trainable_params = 0
    non_trainable_params = 0
    
    param_breakdown = {}
    
    for name, param in model.named_parameters():
        num_params = param.numel()
        total_params += num_params
        
        if param.requires_grad:
            trainable_params += num_params
        else:
            non_trainable_params += num_params
        
        # Get layer type
        layer_type = name.split('.')[0] if '.' in name else 'root'
        if layer_type not in param_breakdown:
            param_breakdown[layer_type] = 0
        param_breakdown[layer_type] += num_params
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': non_trainable_params,
        'breakdown': param_breakdown
    }

parser = argparse.ArgumentParser(description="Do stuff.")

parser.add_argument("--config_file", type=str, default="./configs/combos/clip_mentalbert_graph.yaml")
parser.add_argument("--model", type=str, default="HGNNv8")
# parser.add_argument("--output_dir", type=str, default="twitter")
parser.add_argument("--dataset", type=str, default="twitter")
parser.add_argument("--window_size", type=int, default=128)
parser.add_argument("--position_embeddings", type=str, default="time2vec")
parser.add_argument("--image_embeddings_type", type=str, default="clip")
parser.add_argument("--text_embeddings_type", type=str, default="mentalbert")
parser.add_argument("--fold", type=int, default=0)
parser.add_argument("--missing_seed", type=int, default=40)
parser.add_argument("--missing_rate", type=float, default=0.25, choices=[0, 0.25, 0.5, 0.75, 1])
parser.add_argument("--missing_mechanism", choices=["MCAR", "MAR"], default="MCAR")
parser.add_argument("--mar_alpha", type=float, default=1.0)
parser.add_argument("--elapsed_attribute_mode", choices=["original", "constant", "shuffled"], default="original")
parser.add_argument("--ordinal_attribute_mode", choices=["original", "constant", "shuffled"], default="original")
parser.add_argument("--attribute_seed", type=int, default=40)
parser.add_argument("--metrics_path", type=str, default=None)
parser.add_argument("--batch_size", type=int, default=1)
parser.add_argument("--K", type=int, default=30)
parser.add_argument("--date_threshold", type=int, default=30)


parser.add_argument("--predictions_path", type=str, default=None,
                    help="CSV path for per-user predictions; defaults to a timestamped file in results.")

args = parser.parse_args()
args, cfg = load_args(args)


if __name__ == '__main__':
  model = nomenclature.MODELS[args.model](args)
#   path = "./checkpoints/{}-{}-ws-{}-{}-{}-K-{}".format(
#       args.model,
#       args.dataset,
#       args.window_size,
#       args.image_embeddings_type,
#       args.text_embeddings_type,
#       args.K,
#   )
  path = "./checkpoints/{}-{}-ws-{}-{}-{}-K-{}-date_threshold-{}".format(
      args.model,
      args.dataset,
      args.window_size,
      args.image_embeddings_type,
      args.text_embeddings_type,
      args.K,
      args.date_threshold,
  )
  model_name = [ fn for fn in os.listdir(path) if fn.startswith("fold-{}".format(args.fold)) ][0]
  checkpoint_path = os.path.join(path, model_name)
  print("::: Loading model from:", checkpoint_path)
  state_dict = torch.load(checkpoint_path, weights_only=True)
  state_dict = {key.replace("module.", ""): value for key, value in state_dict.items()}
  model.load_state_dict(state_dict)
  model.eval()
  model.train(False)
  model.cuda()
  
  num_params = count_parameters(model)
  print("::: Model parameters:", num_params)
  print("::: Model loaded.")
  evaluator = nomenclature.EVALUATORS["multimodal-evaluator"](args, model)

  results = evaluator.evaluate_graph(save=False)
  if args.metrics_path:
      results.insert(0, "model", args.model)
      results.insert(0, "mar_alpha", args.mar_alpha if args.missing_mechanism == "MAR" else None)
      results.insert(0, "missing_mechanism", args.missing_mechanism)
      results.insert(0, "missing_rate", args.missing_rate)
      results.insert(0, "seed", args.missing_seed)
      results.insert(0, "fold", args.fold)
      results["n_samples"] = len(evaluator.predictions)
      results["confusion_matrix"] = results["confusion_matrix"].map(lambda x: x.tolist())
      output_path = Path(args.metrics_path)
      output_path.parent.mkdir(parents=True, exist_ok=True)
      if output_path.exists() and output_path.stat().st_size:
          with output_path.open(newline="", encoding="utf-8") as file:
              if next(csv.reader(file), []) != list(results.columns):
                  raise ValueError(f"CSV columns do not match: {output_path}; choose a new metrics path")
      results.to_csv(output_path, mode="a", header=not output_path.exists(), index=False)

  # Save one prediction per evaluated user for comparisons across conditions.
  if args.predictions_path:
      predictions_path = Path(args.predictions_path)
  else:
    #   stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
      predictions_path = Path("results") / "predictions" / (
          f"{args.model}-{args.dataset}-fold-{args.fold}.csv"
      )
  predictions_path.parent.mkdir(parents=True, exist_ok=True)
  evaluator.predictions.to_csv(predictions_path, index=False)
  print("::: Per-user predictions saved to:", predictions_path)

  print(evaluator.__class__.__name__)
  pprint.pprint(results)
