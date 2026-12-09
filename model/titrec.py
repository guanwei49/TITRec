import os
from copy import deepcopy
import numpy as np
from recbole.utils import FeatureType

from recbole.model.abstract_recommender import SequentialRecommender
import math
from sklearn.decomposition import PCA

from model.tsm_mamba import TSM_Mamba
from sentence_transformers import SentenceTransformer
from model.loss import *


class ScaleDotProductAttention(nn.Module):
    """
    compute scale dot product attention

    Query : given sentence that we focused on (decoder)
    Key : every sentence to check relationship with Qeury(encoder)
    Value : every sentence same with Key (encoder)
    """

    def __init__(self):
        super(ScaleDotProductAttention, self).__init__()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, q, k, v, mask=None):
        # input is 4 dimension tensor
        # [batch_size, head, length, d_tensor]
        batch_size, head, length, d_tensor = k.size()

        # 1. dot product Query with Key^T to compute similarity
        k_t = k.transpose(2, 3)  # transpose
        score = (q @ k_t) / math.sqrt(d_tensor)  # scaled dot product

        # 2. apply masking (opt)
        if mask is not None:
            score = score.masked_fill(mask == 0, float('-inf'))

        # 3. pass them softmax to make [0, 1] range
        score = self.softmax(score)

        # 4. multiply with Value
        v = score @ v

        return v, score


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super(MultiHeadAttention, self).__init__()
        self.num_heads = num_heads
        self.attention = ScaleDotProductAttention()
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_concat = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None):
        # 1. dot product with weight matrices
        q, k, v = self.w_q(q), self.w_k(k), self.w_v(v)

        # 2. split tensor by number of heads
        q, k, v = self.split(q), self.split(k), self.split(v)

        # 3. do scale dot product to compute similarity
        out, attention = self.attention(q, k, v, mask=mask)

        # 4. concat and pass to linear layer
        out = self.concat(out)
        out = self.w_concat(out)

        return out

    def split(self, tensor):
        """
        split tensor by number of head

        :param tensor: [batch_size, length, d_model]
        :return: [batch_size, head, length, d_tensor]
        """
        batch_size, length, d_model = tensor.size()

        d_tensor = d_model // self.num_heads
        tensor = tensor.view(batch_size, length, self.num_heads, d_tensor).transpose(1, 2)
        # it is similar with group convolution (split by number of heads)

        return tensor

    def concat(self, tensor):
        """
        inverse function of self.split(tensor : torch.Tensor)

        :param tensor: [batch_size, head, length, d_tensor]
        :return: [batch_size, length, d_model]
        """
        batch_size, head, length, d_tensor = tensor.size()
        d_model = head * d_tensor

        tensor = tensor.transpose(1, 2).contiguous().view(batch_size, length, d_model)
        return tensor


class AggregationLayer(nn.Module):
    def __init__(self, d_model, num_heads, drop_prob=0.1):
        super().__init__()
        self.agg_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model, d_model * 4, drop_prob)

        self.dropout1 = nn.Dropout(p=drop_prob)
        self.dropout2 = nn.Dropout(p=drop_prob)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, q_tokens, k_v_tokens, masks=None):
        # Attention for q_tokens
        q_tokens = q_tokens + self.dropout1(self.agg_attn(q_tokens, k_v_tokens, k_v_tokens, masks))
        q_tokens = self.norm1(q_tokens)

        # Feed Forward Network
        q_tokens = q_tokens + self.dropout2(self.ffn(q_tokens))
        q_tokens = self.norm2(q_tokens)

        return q_tokens


class MambaLayer(nn.Module):
    def __init__(self, d_model, d_state, d_conv, expand, drop_prob, num_layers):
        super().__init__()
        self.num_layers = num_layers
        self.mamba = TSM_Mamba(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.ffn = FeedForward(d_model=d_model, inner_size=d_model * 4, drop_prob=drop_prob)

        self.dropout1 = nn.Dropout(drop_prob)
        self.dropout2 = nn.Dropout(drop_prob)
        self.LayerNorm1 = nn.LayerNorm(d_model, eps=1e-12)
        self.LayerNorm2 = nn.LayerNorm(d_model, eps=1e-12)

    def forward(self, hidden_states, timestamps=None):
        # if self.num_layers == 1:  # one Mamba layer without residual connection
        #     hidden_states = self.dropout1(self.mamba(hidden_states))
        # else:  # stacked Mamba layers with residual connections
        hidden_states = self.dropout1(self.mamba(hidden_states, timestamps=timestamps)) + hidden_states
        hidden_states = self.LayerNorm1(hidden_states)

        hidden_states = hidden_states + self.dropout2(self.ffn(hidden_states))
        hidden_states = self.LayerNorm2(hidden_states)

        return hidden_states


class FeedForward(nn.Module):
    def __init__(self, d_model, inner_size, drop_prob=0.2):
        super().__init__()
        self.w_1 = nn.Linear(d_model, inner_size)
        self.w_2 = nn.Linear(inner_size, d_model)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(drop_prob)

    def forward(self, input_tensor):
        hidden_states = self.w_1(input_tensor)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.w_2(hidden_states)
        return hidden_states


class TITRec(SequentialRecommender):
    def __init__(self, config, dataset):
        super(TITRec, self).__init__(config, dataset)

        self.device = torch.device(config['device'])

        self.rating_list_field = dataset.rating_list_field
        self.timestamp_list_field = dataset.timestamp_list_field
        self.time_field = config['TIME_FIELD']
        # load parameters info
        self.dropout_prob = config["dropout_prob"]

        self.other_parameter_name = ['LLM_embedding'] if 'semantic' in config['input_streams'] else []

        self.stream_names = list(config['input_streams'])
        valid_streams = {'semantic', 'collaborative', 'rating', 'calendar_time'}
        unknown_streams = set(self.stream_names) - valid_streams
        if unknown_streams:
            raise ValueError(f"Unknown input_streams: {sorted(unknown_streams)}. Choose from {sorted(valid_streams)}.")
        if not self.stream_names:
            raise ValueError("input_streams must enable at least one stream.")
        if len(set(self.stream_names)) != len(self.stream_names):
            raise ValueError("input_streams must not contain duplicate stream names.")

        self.LLM_embedding = None
        if 'semantic' in self.stream_names:
            embedding_cache_dir = os.path.join(os.getcwd(), "item_sem_embeddings")
            os.makedirs(embedding_cache_dir, exist_ok=True)
            embedding_cache_name = (
                f"{os.path.split(config['item_sem_embedding_model_path'])[-1]}-"
                f"{dataset.dataset_name}-{dataset.inter_num}-{dataset.item_num}-{dataset.user_num}.pt"
            )
            self.item_sem_embedding_model_file = os.path.join(embedding_cache_dir, embedding_cache_name)

            if os.path.exists(self.item_sem_embedding_model_file):
                self.LLM_embedding = torch.load(self.item_sem_embedding_model_file, map_location=self.device)
            else:
                self.get_item_sem_embedding(config, dataset)
                torch.save(self.LLM_embedding, self.item_sem_embedding_model_file)
            self.LLM_embedding = self.LLM_embedding.float()

        self.hidden_size = config["hidden_size"]
        self.loss_type = config["loss_type"]
        self.num_layers = config["num_layers"]
        self.dropout_prob = config["dropout_prob"]
        self.agg_num_heads = config['agg_num_heads']
        self.timezone_offset_hours = getattr(config, 'time_feature_timezone_offset_hours', 0.0)
        # The calendar-time input stream controls historical time embeddings
        # and target-time-conditioned sequence updates. The independent flag
        # controls fusion of target time into the user representation.
        self.use_prediction_time_context = getattr(
            config, 'use_prediction_time_context', True
        )
        self.use_sequence_time_conditioning = 'calendar_time' in self.stream_names

        # Hyperparameters for Mamba block
        self.d_state = config["d_state"]
        self.d_conv = config["d_conv"]
        self.expand = config["expand"]

        self.collaborative_emb = (nn.Embedding(self.n_items, self.hidden_size, padding_idx=0)
                                  if 'collaborative' in self.stream_names else None)

        self.item_emb_LayerNorms = nn.ModuleList([nn.LayerNorm(self.hidden_size, eps=1e-12) for _ in self.stream_names])
        self.item_emb_dropouts = nn.ModuleList([nn.Dropout(self.dropout_prob) for _ in self.stream_names])

        self.adapter = (nn.Linear(self.LLM_embedding.shape[-1], self.hidden_size)
                        if 'semantic' in self.stream_names else None)

        self.mamba_layers = nn.ModuleList([
            nn.ModuleList([
                MambaLayer(
                    d_model=self.hidden_size,
                    d_state=self.d_state,
                    d_conv=self.d_conv,
                    expand=self.expand,
                    drop_prob=self.dropout_prob,
                    num_layers=self.num_layers,
                ) for _ in range(self.num_layers)]) for _ in self.stream_names
        ])

        # Learnable type embedding for semantic, collaborative, rating, and time streams.
        self.type_embedding = nn.Parameter(
            torch.randn(1, len(self.stream_names), self.hidden_size) * 0.02
        )

        self.agg_layers = nn.ModuleList([nn.ModuleList([
            AggregationLayer(
                d_model=self.hidden_size,
                num_heads=self.agg_num_heads,
                drop_prob=self.dropout_prob,
            ) for _ in range(self.num_layers)
        ]) for _ in self.stream_names
        ])

        self.rating_emb = nn.Linear(1, self.hidden_size) if 'rating' in self.stream_names else None
        # One shared calendar embedding is used by the sequence input and both
        # target-time prediction branches.
        self.calendar_time_emb = (
            nn.Linear(6, self.hidden_size)
            if ('calendar_time' in self.stream_names
                or self.use_prediction_time_context)
            else None
        )
        decoder_input_size = self.hidden_size * len(self.stream_names)
        # Each target-time branch has its own projection from the shared
        # target calendar embedding to the decoder dimension.
        self.prediction_time_projection = (
            nn.Linear(self.hidden_size, decoder_input_size)
            if self.use_prediction_time_context else None
        )
        # Target-time-conditioned gates update the last sequence state. The
        # candidate state is computed only from sequence information.
        self.sequence_time_gate_from_time = (
            nn.Linear(self.hidden_size, decoder_input_size * 2)
            if self.use_sequence_time_conditioning else None
        )
        self.sequence_time_gate_from_sequence = (
            nn.Linear(decoder_input_size, decoder_input_size * 2, bias=False)
            if self.use_sequence_time_conditioning else None
        )
        self.sequence_time_candidate = (
            nn.Linear(decoder_input_size, decoder_input_size)
            if self.use_sequence_time_conditioning else None
        )
        # softplus(0.5413) ~= 1, and keeps the learned gap sensitivity positive.
        self.time_gap_decay_raw = (
            nn.Parameter(torch.tensor(0.54132485))
            if self.use_prediction_time_context else None
        )
        # At zero time gap, sigmoid(4) ~= 0.982, favoring the sequence representation.
        self.time_gap_gate_bias = (
            nn.Parameter(torch.tensor(4.0))
            if self.use_prediction_time_context else None
        )
        self.item_decoder = nn.Linear(decoder_input_size, self.n_items, device=self.device, bias=False)

        self.user_item_loss_fct = KLDivergenceLoss(lambda_weight=config['lambda'])

        self.apply(self._init_weights)
        if self.sequence_time_gate_from_time is not None:
            # Initially favor retaining the original sequence representation.
            with torch.no_grad():
                self.sequence_time_gate_from_time.bias[:decoder_input_size].fill_(2.0)

        if (self.collaborative_emb is not None and self.LLM_embedding is not None
                and self.LLM_embedding.shape[-1] >= self.hidden_size
                and self.LLM_embedding.shape[0] >= self.hidden_size):
            pca = PCA(n_components=self.hidden_size)
            self.collaborative_emb.weight = nn.Parameter(
                torch.tensor(pca.fit_transform(self.LLM_embedding.detach().cpu().numpy()), dtype=torch.float32))

        if (self.LLM_embedding is not None and self.LLM_embedding.shape[-1] >= decoder_input_size
                and self.LLM_embedding.shape[0] >= decoder_input_size):
            pca2 = PCA(n_components=decoder_input_size)
            self.item_decoder.weight = nn.Parameter(
                torch.tensor(pca2.fit_transform(self.LLM_embedding.detach().cpu().numpy()), dtype=torch.float32))

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def get_item_sem_embedding(self, config, dataset):
        self.logger.info('Modeling semantic information of item.')
        ### Item ontology features
        item_sen = "Below is the item's information: "
        for k, v in dataset.item_feat.interaction.items():
            if k == config['ITEM_ID_FIELD']:
                continue

            if dataset.field2type[k] == FeatureType.FLOAT or dataset.field2type[k] == FeatureType.FLOAT_SEQ:
                feat_sen = v.numpy().astype(str)
            else:
                field2id_token = deepcopy(dataset.field2id_token[k])
                field2id_token[0] = ''
                feat_sen = field2id_token[v]

            if dataset.field2type[k] == FeatureType.TOKEN_SEQ or dataset.field2type[k] == FeatureType.FLOAT_SEQ:
                feat_sen = np.array([" ".join(filter(None, feat_sen[i])) for i in range(feat_sen.shape[0])])

            # REPLACE THE not given feature
            if dataset.field2type[k] == FeatureType.TOKEN_SEQ or dataset.field2type[k] == FeatureType.TOKEN:
                feat_sen[feat_sen == ''] = 'N/A'
            if dataset.field2type[k] == FeatureType.FLOAT:
                feat_sen[feat_sen == 'inf'] = 'N/A'

            if isinstance(item_sen, str):
                item_sen = np.char.add(item_sen + f"*{k}*: ",
                                       feat_sen.astype('U200'))  # feat_sen.astype('U200'): Truncate long names
            else:
                item_sen = np.char.add(item_sen, f"; *{k}*: ")
                item_sen = np.char.add(item_sen, feat_sen.astype('U200'))
        # print(item_sen)

        model_file = config['item_sem_embedding_model_path']
        model = SentenceTransformer(model_file).to(self.device)
        model.eval()

        self.LLM_embedding = torch.tensor(model.encode(list(item_sen)), device=self.device)

        del model

    def forward(self, emb_list, item_seq_len, item_seq_time, next_time=None):
        view_shape = emb_list[0].shape

        for j in range(self.num_layers):
            for i, embedding in enumerate(emb_list):
                emb_list[i] = embedding.view((-1, self.hidden_size))

            all_emb = torch.stack(emb_list, dim=1)

            for i, embedding in enumerate(emb_list):
                emb_list[i] = self.agg_layers[i][j](embedding.unsqueeze(1), all_emb).squeeze().view(view_shape)

            for i, embedding in enumerate(emb_list):
                emb_list[i] = self.mamba_layers[i][j](embedding, timestamps=item_seq_time)

        item_emb = torch.concatenate(emb_list, dim=-1)

        sequence_repr = self.gather_indexes(item_emb, item_seq_len - 1)
        if next_time is None:
            return sequence_repr
        return self.fuse_prediction_time(
            sequence_repr, item_seq_len, item_seq_time, next_time
        )

    def calendar_time_features(self, timestamps, item_seq):
        """Encode time of day, day of week, and annual season as cyclic sin/cos features.

        Timestamps are Unix seconds. The optional offset lets datasets use their local
        wall-clock timezone; zero means UTC. Padding positions are forced to zero.
        """
        # Keep Unix-second precision for modulo operations before casting features to float32.
        seconds = timestamps.to(torch.float64) + float(self.timezone_offset_hours) * 3600.0
        day_seconds = 86400.0
        day_index = torch.floor(seconds / day_seconds)
        second_of_day = torch.remainder(seconds, day_seconds)
        hour_angle = 2.0 * math.pi * second_of_day / day_seconds
        weekday_angle = 2.0 * math.pi * torch.remainder(day_index + 3, 7) / 7.0  # Unix epoch was Thursday.
        year_days = 365.2425
        season_angle = 2.0 * math.pi * torch.remainder(day_index, year_days) / year_days
        features = torch.stack((
            torch.sin(hour_angle), torch.cos(hour_angle),
            torch.sin(weekday_angle), torch.cos(weekday_angle),
            torch.sin(season_angle), torch.cos(season_angle),
        ), dim=-1)
        features = features.to(torch.float32)
        return features * (item_seq != 0).unsqueeze(-1).to(features.dtype)

    def build_stream_embeddings(self, item_seq, rating_seq, item_seq_time):
        """Build enabled input streams in the same order as ``self.stream_names``."""
        embeddings = {
            'semantic': lambda: self.adapter(self.LLM_embedding)[item_seq],
            'collaborative': lambda: self.collaborative_emb(item_seq),
            'rating': lambda: self.rating_emb(rating_seq.unsqueeze(-1)),
            'calendar_time': lambda: self.calendar_time_emb(
                self.calendar_time_features(item_seq_time, item_seq)
            ),
        }
        return [embeddings[name]() for name in self.stream_names]

    def fuse_prediction_time(self, sequence_repr, item_seq_len, item_seq_time, next_time):
        """Condition the sequence state on target time, then apply interval fusion."""
        if (self.prediction_time_projection is None
                and self.sequence_time_gate_from_time is None):
            return sequence_repr

        next_time = next_time.to(device=item_seq_time.device, dtype=torch.float64)
        if next_time.dim() not in (1, 2):
            raise ValueError("next_time must have shape [B] or [B, K].")

        # target_time_list is zero-padded when fewer than K future targets
        # are available; mark only real target timestamps as valid queries.
        query_mask = next_time.ne(0).to(dtype=torch.long)
        time_features = self.calendar_time_features(next_time, query_mask)
        target_time_repr = self.calendar_time_emb(time_features)
        if next_time.dim() == 2:
            # Apply a distinct target-time modulation to the shared history
            # representation for each of its K future targets.
            sequence_repr = sequence_repr.unsqueeze(1)

        if self.sequence_time_gate_from_time is not None:
            gate_logits = (
                self.sequence_time_gate_from_time(target_time_repr)
                + self.sequence_time_gate_from_sequence(sequence_repr)
            )
            update_logits, reset_logits = gate_logits.chunk(2, dim=-1)
            update_gate = torch.sigmoid(update_logits)
            reset_gate = torch.sigmoid(reset_logits)
            candidate_repr = torch.tanh(
                self.sequence_time_candidate(reset_gate * sequence_repr)
            )
            sequence_repr = (
                update_gate * sequence_repr
                + (1.0 - update_gate) * candidate_repr
            )

        if self.prediction_time_projection is None:
            return sequence_repr

        last_index = (item_seq_len - 1).clamp_min(0).unsqueeze(1)
        last_time = item_seq_time.gather(1, last_index).squeeze(1).to(torch.float64)
        if next_time.dim() == 1:
            time_gap = next_time - last_time
        else:
            time_gap = next_time - last_time.unsqueeze(1)

        gap_days = torch.log1p(time_gap.clamp_min(0.0) / 86400.0)
        decay_strength = torch.nn.functional.softplus(self.time_gap_decay_raw)
        sequence_weight = torch.sigmoid(
            self.time_gap_gate_bias - decay_strength * gap_days
        ).to(dtype=sequence_repr.dtype).unsqueeze(-1)

        time_repr = self.prediction_time_projection(target_time_repr)
        if next_time.dim() == 2 and sequence_repr.dim() == 2:
            sequence_repr = sequence_repr.unsqueeze(1)
        return sequence_weight * sequence_repr + (1.0 - sequence_weight) * time_repr

    def calculate_loss(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        target_id_list = interaction['target_id_list']
        rating_seq = interaction[self.rating_list_field]
        item_seq_time = interaction[self.timestamp_list_field]
        target_time_list = interaction['target_time_list']
        target_rating_list = interaction['target_rating_list']

        max_len = item_seq_len.max()

        item_seq = item_seq[:, :max_len]
        rating_seq = rating_seq[:, :max_len]
        item_seq_time = item_seq_time[:, :max_len]
        last_input_index = (item_seq_len - 1).clamp_min(0).unsqueeze(1)
        last_input_time = item_seq_time.gather(1, last_input_index).squeeze(1)

        emb_list = self.build_stream_embeddings(item_seq, rating_seq, item_seq_time)

        for i, embeding in enumerate(emb_list):
            emb_list[i] = self.item_emb_LayerNorms[i](self.item_emb_dropouts[i](embeding)) + self.type_embedding[:, i,
                                                                                             :].unsqueeze(1)
        # Each future target gets its own time-conditioned representation.
        user_embedding = self.forward(
            emb_list, item_seq_len, item_seq_time, next_time=target_time_list
        )
        logits = self.item_decoder(user_embedding)  # [B, K, n_items]

        user_item_loss = self.user_item_loss_fct(
            logits,
            target_id_list,
            target_time_list,
            target_rating_list,
            last_input_time,
        )

        return user_item_loss

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        rating_seq = interaction[self.rating_list_field]
        item_seq_time = interaction[self.timestamp_list_field]

        max_len = item_seq_len.max()

        item_seq = item_seq[:, :max_len]
        rating_seq = rating_seq[:, :max_len]
        item_seq_time = item_seq_time[:, :max_len]

        emb_list = self.build_stream_embeddings(item_seq, rating_seq, item_seq_time)

        for i, embeding in enumerate(emb_list):
            emb_list[i] = self.item_emb_LayerNorms[i](self.item_emb_dropouts[i](embeding)) + self.type_embedding[:, i, :].unsqueeze(1)

        user_embedding = self.forward(
            emb_list,
            item_seq_len,
            item_seq_time,
            next_time=interaction[self.time_field].reshape(-1),
        )

        scores = self.item_decoder(user_embedding)  # [B, n_items]
        return scores

    def predict(self, interaction):
        raise NotImplementedError("Functon 'predict' is not implemented")
