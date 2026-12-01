from pathlib import Path
from datetime import datetime
import torch
import numpy as np
import nomenclature
import pandas as pd
from tqdm import tqdm
from scipy import stats
from sklearn import metrics
from evaluators import BaseEvaluator
# from torch.utils.data import DataLoader
from torch_geometric.loader import DataLoader  # not torch.utils.data

class MultimodalEvaluator(BaseEvaluator):
    def __init__(self, args, model, kind="test"):
        super().__init__(args, model)
        self.num_runs = 1
        self.dataset = nomenclature.DATASETS[self.args.dataset]
        # Training constructs its validation dataset separately. Final evaluation
        # must use held-out test users; kind="valid" remains available explicitly.
        self.test_dataset = self.dataset(args=args, kind=kind)

        self.test_dataloader = DataLoader(
            self.test_dataset,
            batch_size=args.batch_size,
            num_workers=2,
            pin_memory=False,
            shuffle=False,
        )

    def _save_predictions(self, users, labels, predictions, probabilities):
        """Export one row per evaluated user for comparisons across runs."""
        if not (len(users) == len(labels) == len(predictions) == len(probabilities)):
            raise ValueError("User IDs, labels and predictions must have matching lengths")
        configured_path = getattr(self.args, "predictions_path", None)
        if configured_path:
            path = Path(configured_path)
        else:
            directory = Path("results") / (getattr(self.args, "output_dir", None) or "predictions")
            model = getattr(self.args, "model", "model")
            fold = getattr(self.args, "fold", 0)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            path = directory / f"{model}-{self.args.dataset}-fold-{fold}-{stamp}-predictions.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "user_id": users,
            "true_label": labels,
            "predicted_class": [int(value) for value in predictions],
            "probability": probabilities,
            "correct": [int(pred == label) for pred, label in zip(predictions, labels)],
            "model": getattr(self.args, "model", "model"),
            "dataset": self.args.dataset,
            "fold": getattr(self.args, "fold", 0),
        }).to_csv(path, index=False)
        self.predictions_path = path
        print(f"::: Per-user predictions saved to: {path}")

    def trainer_evaluate(self, step):
        print("Running Evaluation.")
        results = self.evaluate(save=False)
        return results[-1]["f1"]

    def evaluate(self, save=True):
        y_preds = []
        y_preds_proba = []
        true_labels = []
        users = []
        offset = 0
        self.model.eval()

        with torch.no_grad():
            for i, batch in enumerate(
                tqdm(self.test_dataloader, total=len(self.test_dataloader))
            ):
                for key, value in batch.items():
                    # print(key, value.shape)
                    batch[key] = value.to(nomenclature.device)

                # if  batch["image_mask_ori"].sum() == 0:
                #     continue

                # # if batch["text_mask"].sum().item() <= 64: # 0 < batch["image_mask"].sum().item() / batch["text_mask"].sum().item()  <= 0.1:
                # #     pass
                # else:
                #     continue
                # print(batch["image_mask"].sum().item(), batch["text_mask"].sum().item())


                output = self.model(batch)["probas"].detach().cpu().numpy().ravel()

                labels = batch["label"].detach().cpu().numpy().ravel()

                y_preds.extend(np.round(output))
                y_preds_proba.extend(output)
                true_labels.extend(labels)
                users.extend(self.test_dataset.users[offset:offset + len(labels)])
                offset += len(labels)
        print("::: Evaluation done.")
        print("Number of samples evaluated:", len(true_labels))
        y_preds = np.array(y_preds)
        y_preds_proba = np.array(y_preds_proba)
        true_labels = np.array(true_labels)

        self.predictions = pd.DataFrame({
            "user_id": users,
            "true_label": true_labels,
            "predicted_class": y_preds.astype(int),
            "probability": y_preds_proba,
            "correct": (y_preds == true_labels).astype(int),
            "model": getattr(self.args, "model", "model"),
            "dataset": self.args.dataset,
            "fold": getattr(self.args, "fold", 0),
        })
        if save:
            self._save_predictions(users, true_labels, y_preds, y_preds_proba)

        fpr, tpr, thresholds = metrics.roc_curve(true_labels, y_preds_proba, pos_label=1)
        acc = metrics.accuracy_score(true_labels, y_preds)
        auc = metrics.auc(fpr, tpr)
        precision = metrics.precision_score(true_labels, y_preds)
        recall = metrics.recall_score(true_labels, y_preds)
        f1 = metrics.f1_score(true_labels, y_preds)

        cm = metrics.confusion_matrix(true_labels, y_preds)

        results = pd.DataFrame([{
                "f1": f1,
                "recall": recall,
                "precision": precision,
                "auc": auc,
                "accuracy": acc,
                "confusion_matrix": cm
            }]
            
        )

        return results

    def evaluate_graph(self, save=True):
        self.model.eval()
        torch.set_grad_enabled(False)

        all_preds, all_probas, all_labels = [], [], []
        users = []
        offset = 0

        for i, batch in enumerate(tqdm(self.test_dataloader, total=len(self.test_dataloader))):
            # The loader uses shuffle=False; advance even when a batch is skipped.
            batch_size = int(batch["label"].numel())
            batch_users = self.test_dataset.users[offset:offset + batch_size]
            offset += batch_size
            batch = batch.to(nomenclature.device)
            # print(batch["text"]["x"].shape, batch["image"]["x"].shape)
            # if 128 <= batch["text"]["x"].shape[0]: #0 < batch["image"]["x"].shape[0] / batch["text"]["x"].shape[0]  <= 0.2:
            #     pass
            # else:
            #     continue
            # if "img_mask_ori" in batch and batch["img_mask_ori"].sum().item() == 0: ## ablation study on missing data
            #     continue

            # print(batch["text"]["x"].shape, batch["image"]["x"].shape)

            output = self.model(batch)["probas"].detach().cpu().numpy().ravel()
            labels = batch["label"].detach().cpu().numpy().ravel()

            all_preds.extend(np.round(output))
            all_probas.extend(output)
            all_labels.extend(labels)
            users.extend(batch_users)

        print("::: Evaluation done.")
        print("Number of samples evaluated:", len(all_labels))
        # Now compute metrics
        all_preds = np.array(all_preds)
        all_probas = np.array(all_probas)
        all_labels = np.array(all_labels)

        self.predictions = pd.DataFrame({
            "user_id": users,
            "true_label": all_labels,
            "predicted_class": all_preds.astype(int),
            "probability": all_probas,
            "correct": (all_preds == all_labels).astype(int),
            "model": getattr(self.args, "model", "model"),
            "dataset": self.args.dataset,
            "fold": getattr(self.args, "fold", 0),
        })
        if save:
            self._save_predictions(users, all_labels, all_preds, all_probas)

        fpr, tpr, _ = metrics.roc_curve(all_labels, all_probas, pos_label=1)
        auc = metrics.auc(fpr, tpr)
        acc = metrics.accuracy_score(all_labels, all_preds)
        precision = metrics.precision_score(all_labels, all_preds)
        recall = metrics.recall_score(all_labels, all_preds)
        f1 = metrics.f1_score(all_labels, all_preds)

        cm = metrics.confusion_matrix(all_labels, all_preds)

        results = pd.DataFrame([{
            "f1": f1, "recall": recall, "precision": precision,
            "auc": auc, "accuracy": acc,
            "confusion_matrix": cm
        }])
        
        # if save:
        #     results.to_csv(
        #         f"results/{self.args.output_dir}/{self.args.group}-{self.args.name}.csv",
        #         index=False,
        #     )

        return results
