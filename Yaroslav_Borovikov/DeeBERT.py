import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig, AutoModelForSequenceClassification
from transformers.modeling_outputs import SequenceClassifierOutput
from peft import LoraConfig, get_peft_model

class BertHighway(nn.Module):
    """Классификатор-выход (highway) после промежуточного слоя."""
    def __init__(self, config):
        super().__init__()
        self.pooler = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, hidden_states):
        # hidden_states: [batch, seq_len, hidden]
        pooled = hidden_states[:, 0, :]  # [CLS]
        """
        В официальной реализации DeeBERT BertHighway использует BertPooler для обработки [CLS] токена. 
        А BertPooler в оригинальном BERT по умолчанию использует tanh в качестве функции активации. 
        Авторы BERT поясняли, что выбор tanh был сделан на ранних этапах «для повышения интерпретируемости», 
        и на самом деле «возможно, не имеет значения, какая функция используется».
        """
        pooled = torch.tanh(self.pooler(pooled))
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        return logits


class RuBertDeeBert(nn.Module):
    """
    DeeBERT на основе ruBert-base.
    Двухэтапное обучение:
      1) train_highway=False: обучаем только backbone + финальный классификатор
      2) train_highway=True: backbone заморожен, обучаем highway-слои
    """
    def __init__(self, model_name="ai-forever/ruBert-base", num_labels=2):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name, num_labels=num_labels)
        self.bert = AutoModel.from_pretrained(model_name, config=self.config)
        self.num_layers = self.config.num_hidden_layers

        # Финальный классификатор (последний выход, не highway)
        self.dropout = nn.Dropout(self.config.hidden_dropout_prob)
        self.classifier = nn.Linear(self.config.hidden_size, num_labels)

        # Highway после каждого слоя
        self.highway = nn.ModuleList([
            BertHighway(self.config) for _ in range(self.num_layers)
        ])

        # Пороги энтропии для раннего выхода (по умолчанию отключены)
        # -1 означает "не выходить на этом слое"
        self.early_exit_entropy = [-1.0] * self.num_layers

    def set_early_exit_entropy(self, entropy_list):
        """Установить пороги энтропии. entropy_list длины num_layers."""
        assert len(entropy_list) == self.num_layers
        self.early_exit_entropy = entropy_list

    def forward(self, input_ids, attention_mask, labels=None,
                train_highway=False, output_layer=-1, return_exit_layer=False):
        """
        output_layer: если >=0, вернуть логиты только с этого слоя.
        train_highway: если True, обучаем highway (backbone заморожен).
        return_exit_layer: если True, вернуть (SequenceClassifierOutput, exit_layer),
                        где exit_layer — номер слоя выхода (1..num_layers).
                        При batch_size > 1 решение принимается по средней энтропии
                        батча, поэтому exit_layer будет одним числом на батч.
        """
        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        # hidden_states: tuple длины num_layers + 1 (эмбеддинги + выходы слоёв)
        hidden_states = outputs.hidden_states

        all_highway_logits = []
        all_entropies = []

        # Проходим по промежуточным слоям (1 .. num_layers-1)
        for i in range(self.num_layers - 1):
            # hidden_states[i+1] — выход после слоя i
            h = hidden_states[i + 1]
            logits = self.highway[i](h)
            all_highway_logits.append(logits)

            # Энтропия для early exit (только на инференсе)
            if not self.training:
                probs = torch.softmax(logits, dim=-1)
                ent = -torch.sum(probs * torch.log(probs + 1e-12), dim=-1).mean().item()
                all_entropies.append(ent)

                if self.early_exit_entropy[i] >= 0 and ent < self.early_exit_entropy[i]:
                    # Ранний выход: возвращаем логиты этого слоя
                    result = SequenceClassifierOutput(logits=logits)
                    if return_exit_layer:
                        return result, i + 1  # слой i+1 (нумерация с 1)
                    return result

        # Финальный слой (последний)
        final_h = hidden_states[-1]
        pooled = final_h[:, 0, :]
        pooled = self.dropout(pooled)
        final_logits = self.classifier(pooled)

        # Если запрошен конкретный слой для инференса
        if output_layer >= 0:
            if output_layer < len(all_highway_logits):
                result = SequenceClassifierOutput(logits=all_highway_logits[output_layer])
            else:
                result = SequenceClassifierOutput(logits=final_logits)
            if return_exit_layer:
                # При output_layer выход принудительный; возвращаем запрошенный слой
                return result, (output_layer + 1 if output_layer < len(all_highway_logits) else self.num_layers)
            return result

        # Вычисление loss
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            if train_highway:
                # Обучаем только highway: суммируем loss со всех highway (кроме последнего, которого нет)
                loss = 0.0
                for logits in all_highway_logits:
                    loss += loss_fct(logits, labels)
                # В оригинале DeeBERT для highway-этапа исключают финальный классификатор
            else:
                # Обычный fine-tune: loss только с финального классификатора
                loss = loss_fct(final_logits, labels)

        result = SequenceClassifierOutput(
            loss=loss,
            logits=final_logits if not train_highway else None,
            hidden_states=None,
        )
        if return_exit_layer:
            return result, self.num_layers
        return result

def count_parameters(model):
    s = size(model)
    total = s['total']
    print(f"Всего параметров:      {total:,}")
    print(f"Обучаемых:             {s['trainable']:,} ({100*s['trainable']/total:.2f}%)")
    print(f"Замороженных:          {s['non_trainable']:,} ({100*s['non_trainable']/total:.2f}%)")
    return s['total'], s['trainable'], s['non_trainable']


def freeze_backbone(model):
    """Заморозить backbone и финальный классификатор для этапа train_highway."""
    for param in model.bert.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = False


def unfreeze_backbone(model):
    """Разморозить всё для обычного fine-tune."""
    for param in model.parameters():
        param.requires_grad = True

def apply_lora_to_backbone(model, r=8, lora_alpha=16):
    """Применить LoRA только к слоям внимания backbone BERT."""
    lora_config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=["query", "value"],
        lora_dropout=0.1,
        bias="none",
        task_type="FEATURE_EXTRACTION",  # не добавляет дополнительную голову классификации
    )
    # Оборачиваем только self.bert, не трогая Highway и classifier
    model.bert = get_peft_model(model.bert, lora_config)
    return model

def count_lora_parameters(model):
    lora_params = 0
    other_trainable = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lora" in name.lower():
            lora_params += p.numel()
        else:
            other_trainable += p.numel()
    print(f"LoRA-параметры:        {lora_params}")
    print(f"Прочие обучаемые:      {other_trainable}")
    print(f"Итого обучаемых:       {lora_params + other_trainable}")

def count_parameters_by_component(model):
    def _count(module):
        return sum(p.numel() for p in module.parameters())

    def _count_trainable(module):
        return sum(p.numel() for p in module.parameters() if p.requires_grad)

    components = {
        "bert (backbone)": model.bert,
        "highway": model.highway,
        "classifier": model.classifier,
    }
    print(f"{'Компонент':<20} {'Всего':>15} {'Обучаемых':>15}")
    print("-" * 52)
    for name, module in components.items():
        print(f"{name:<20} {_count(module):>15,} {_count_trainable(module):>15,}")