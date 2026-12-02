import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from tqdm import tqdm
from contextlib import nullcontext
from torch.cuda.amp import autocast
from datasets.SPRSound_dataloader import get_class_names

def evaluate_model(model, task_type, val_loader, experiment, epoch, criterion, early_stop, val_set_type=None,
                   val_set_year=None, use_amp=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    val_loss_sum = 0.0

    with torch.no_grad():
        for batch_idx, (inputs, labels) in tqdm(enumerate(val_loader),
                                                total=len(val_loader),
                                                desc="Validating"):
            inputs, labels = inputs.to(device), labels.to(device)

            # 使用自动混合精度
            with autocast() if use_amp else nullcontext():
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            # 计算当前批次的损失并累加
            val_loss_sum += loss.item()

            experiment.log_metric("val_loss", val_loss_sum / (batch_idx + 1),
                                  step=(epoch * len(val_loader) + batch_idx))

        val_loss_avg = val_loss_sum / len(val_loader)
        print(f'Epoch {epoch}: Validation Loss = {val_loss_avg}')

        # print(
        #     f"verifying the output labels for task_type_{task_type}: [[[[ epoch_{epoch},  all_preds_{all_preds},  all_labels_{all_labels} ]]]]")

        # 计算验证集的指标
        class_names = get_class_names(task_type)
        conf_matrix = confusion_matrix(
        all_labels,
        all_preds,
        labels=np.arange(len(class_names)) )
        (per_class_sensitivity, per_class_specificity, sensitivity, specificity, overall_average_score, overall_harmonic_score, overall_score) = calculate_metrics(
          all_labels, all_preds, task_type)

        # 记录验证集指标到Comet
        suffix = f"task_type_{task_type}_{val_set_type}_{val_set_year}" if val_set_type else f"task_type_{task_type}_{val_set_year}"

        # 记录验证集的指标到Comet，添加合适的后缀来区分不同验证集的指标
        experiment.log_metric(f"val_accuracy_{suffix}", 100 * correct / total, step=epoch)
        # Official SPRSound metrics
        experiment.log_metric(f"val_sensitivity_{suffix}", float(sensitivity), step=epoch)
        experiment.log_metric(f"val_specificity_{suffix}", float(specificity), step=epoch)
        # Optional: retain macro OvR metrics for diagnostic purposes
        if task_type != 11:
          experiment.log_metric(f"val_macro_ovr_sensitivity_{suffix}",float(np.mean(per_class_sensitivity)),step=epoch)
          experiment.log_metric(f"val_macro_ovr_specificity_{suffix}",float(np.mean(per_class_specificity)),step=epoch)
        experiment.log_metric(f"val_average_score_{suffix}", overall_average_score, step=epoch)
        experiment.log_metric(f"val_harmonic_score_{suffix}", overall_harmonic_score, step=epoch)
        experiment.log_metric(f"val_overall_score_{suffix}", overall_score, step=epoch)

        # 记录混淆矩阵到Comet
        if task_type == 11:
            # 修改混淆矩阵记录部分
            class_names = get_class_names(task_type)
            experiment.log_confusion_matrix(
                matrix=conf_matrix,
                labels=class_names,  # 使用相同的类别名称列表
                step=epoch,
                file_name=f"confusion_matrix_{suffix}.png",
                title=f"Confusion Matrix {suffix}"
            )
        elif task_type == 12:
            # 修改混淆矩阵记录部分
            class_names = get_class_names(task_type)
            experiment.log_confusion_matrix(
                matrix=conf_matrix,
                labels=class_names,  # 使用相同的类别名称列表
                step=epoch,
                file_name=f"confusion_matrix_{suffix}.png",
                title=f"Confusion Matrix {suffix}"
            )
        elif task_type == 21:
            # 修改混淆矩阵记录部分
            class_names = get_class_names(task_type)
            experiment.log_confusion_matrix(
                matrix=conf_matrix,
                labels=class_names,  # 使用相同的类别名称列表
                step=epoch,
                file_name=f"confusion_matrix_{suffix}.png",
                title=f"Confusion Matrix {suffix}"
            )
        elif task_type == 22:
            # 修改混淆矩阵记录部分
            class_names = get_class_names(task_type)
            experiment.log_confusion_matrix(
                matrix=conf_matrix,
                labels=class_names,  # 使用相同的类别名称列表
                step=epoch,
                file_name=f"confusion_matrix_{suffix}.png",
                title=f"Confusion Matrix {suffix}"
            )

    return (
    100 * correct / total,
    per_class_sensitivity,
    per_class_specificity,
    sensitivity,
    specificity,
    overall_average_score,
    overall_harmonic_score,
    overall_score), val_loss_avg
                   

def calculate_metrics(all_labels, all_preds, task_type):
    # Fixed class order
    class_names = get_class_names(task_type)
    num_classes = len(class_names)

    conf_matrix = confusion_matrix(
        all_labels,
        all_preds,
        labels=np.arange(num_classes)
    )

    total_samples = np.sum(conf_matrix)

    # Identify Normal and Poor Quality classes by name
    def normalize_name(name):
        return "".join(
            ch.lower() for ch in str(name) if ch.isalnum()
        )

    normalized_names = [
        normalize_name(name) for name in class_names
    ]

    normal_indices = [
        i for i, name in enumerate(normalized_names)
        if name == "n" or name.startswith("normal")
    ]

    poor_quality_indices = [
        i for i, name in enumerate(normalized_names)
        if name == "pq" or name.startswith("poorquality")
    ]

    if len(normal_indices) != 1:
        raise ValueError(
            f"Cannot uniquely identify Normal class: {class_names}"
        )

    normal_idx = normal_indices[0]

    # All non-Normal and non-Poor-Quality classes
    # are treated as adventitious sound categories.
    adventitious_indices = [
        i for i in range(num_classes)
        if i != normal_idx and i not in poor_quality_indices
    ]

    if len(adventitious_indices) == 0:
        raise ValueError("No adventitious classes found.")

    # --------------------------------------------------
    # 1. Per-class OvR metrics (diagnostic only)
    # --------------------------------------------------
    per_class_sensitivities = []
    per_class_specificities = []

    for i in range(num_classes):
        tp = conf_matrix[i, i]
        row_sum = np.sum(conf_matrix[i, :])
        col_sum = np.sum(conf_matrix[:, i])

        fn = row_sum - tp
        fp = col_sum - tp
        tn = total_samples - row_sum - col_sum + tp

        se_i = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        sp_i = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        per_class_sensitivities.append(se_i)
        per_class_specificities.append(sp_i)

    per_class_sensitivities = np.asarray(
        per_class_sensitivities
    )
    per_class_specificities = np.asarray(
        per_class_specificities
    )

    # --------------------------------------------------
    # 2. Official SPRSound Sensitivity and Specificity
    # --------------------------------------------------

    # Sensitivity:
    # Correctly recognized adventitious records /
    # Total actual adventitious records
    total_adventitious = np.sum(
        conf_matrix[adventitious_indices, :]
    )

    correct_adventitious = np.sum(
        np.diag(conf_matrix)[adventitious_indices]
    )

    sensitivity = (
        correct_adventitious / total_adventitious
        if total_adventitious > 0 else 0.0
    )

    # Specificity:
    # Correctly recognized Normal records /
    # Total actual Normal records
    total_normal = np.sum(conf_matrix[normal_idx, :])

    correct_normal = conf_matrix[normal_idx, normal_idx]

    specificity = (
        correct_normal / total_normal
        if total_normal > 0 else 0.0
    )

    # --------------------------------------------------
    # 3. Official SPRSound overall scores
    # --------------------------------------------------

    average_score = (sensitivity + specificity) / 2

    harmonic_score = (
        2 * sensitivity * specificity /
        (sensitivity + specificity)
        if (sensitivity + specificity) > 0 else 0.0
    )

    overall_score = (average_score + harmonic_score) / 2

    # Preserve the original return structure:
    # Binary task returns scalar details;
    # multiclass tasks return per-class OvR diagnostics.
    if task_type == 11:
        sensitivity_details = sensitivity
        specificity_details = specificity
    else:
        sensitivity_details = per_class_sensitivities
        specificity_details = per_class_specificities

    return (
        sensitivity_details,
        specificity_details,
        sensitivity,
        specificity,
        average_score,
        harmonic_score,
        overall_score
    )
