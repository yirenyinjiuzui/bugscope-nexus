"""Web checkpoint adapter. The cross-attention JDT experiment is a separate run."""
import math
import re
from pathlib import Path


def describe(message, diff):
    """Preserve the four dynamic features used by the original web application."""
    lines = diff.splitlines()
    added = [s[1:].strip() for s in lines if s.startswith('+') and not s.startswith('+++')]
    deleted = [s[1:].strip() for s in lines if s.startswith('-') and not s.startswith('---')]
    files = len(re.findall(r'^diff --git', diff, flags=re.M)) or 1
    fix = any(word in message.lower() for word in ('fix', 'bug', 'issue', 'patch'))
    return dict(added=len(added), deleted=len(deleted), files=files, fix=fix), (
        message + ' [ADD] ' + ' '.join(added) + ' [DEL] ' + ' '.join(deleted)
    )


def feature_vector(metrics):
    # Ten fixed web defaults. These are not measurements of repository history.
    return [math.log1p(metrics[k]) for k in ('added', 'deleted', 'files')] + [
        1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(metrics['fix'])
    ]


class LocalModel:
    """Load a trusted local web checkpoint without downloading model files."""
    def __init__(self, checkpoint, tokenizer_dir='microsoft/codebert-base'):
        import torch
        from transformers import RobertaConfig, RobertaModel, RobertaTokenizer

        self.tokenizer = RobertaTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
        config = RobertaConfig.from_pretrained(tokenizer_dir, local_files_only=True)
        config.vocab_size = 50267
        state = torch.load(Path(checkpoint), weights_only=True, map_location='cpu',
                           mmap=True)['model_state_dict']
        with torch.device('meta'):
            self.encoder = RobertaModel(config)
            self.project = torch.nn.Linear(14, 768)
            self.output = torch.nn.Linear(1536, 1)
        for module, prefix in ((self.encoder, 'encoder.'),
                               (self.project, 'classifier.manual_dense.'),
                               (self.output, 'classifier.out_proj_new.')):
            weights = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
            module.load_state_dict(weights, strict=True, assign=True)
            module.eval()
        # Position IDs are non-persistent buffers and aren't in the checkpoint.
        self.encoder.embeddings.position_ids = torch.arange(config.max_position_embeddings).unsqueeze(0)
        self.encoder.embeddings.token_type_ids = torch.zeros((1, config.max_position_embeddings),
                                                              dtype=torch.long)

    def score(self, message, diff):
        import torch
        metrics, text = describe(message, diff)
        encoded = self.tokenizer(text, truncation=True, max_length=512, padding='max_length',
                                 return_tensors='pt')
        with torch.inference_mode():
            cls = self.encoder(input_ids=encoded['input_ids'],
                               attention_mask=encoded['attention_mask']).last_hidden_state[:, 0]
            numeric = torch.tanh(self.project(torch.tensor([feature_vector(metrics)])))
            value = torch.sigmoid(self.output(torch.cat((cls, numeric), dim=1))).item()
        if not 0 <= value <= 1:
            raise ValueError('Non-finite model score')
        return value

