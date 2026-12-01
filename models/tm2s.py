import torch
import torch.nn as nn
from models.time2vec import Time2Vec
from models.layers.attention import SCL

torch.manual_seed(28)

class MoodShift(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, state_selection_threshold=0.):
        super(MoodShift, self).__init__()
        self.hidden_size = hidden_size
        self.state_selection_threshold = state_selection_threshold
        self.i2h = nn.Linear(input_size + hidden_size, hidden_size)
        self.h2o = nn.Linear(hidden_size, output_size)
        self.activation = nn.Tanh()
    
    def forward(self, input, hidden):
        combined = torch.cat((input, hidden), 1)
        hidden = self.i2h(combined)
        hidden = self.activation(hidden)
        mask = (hidden > self.state_selection_threshold).float()
        hidden = hidden * mask
        output = self.h2o(hidden)
        return output, hidden
    
    def init_hidden(self, batch_size):
        return torch.rand(batch_size, self.hidden_size)
    
class TM2S(torch.nn.Module):
    def __init__(self, args):
        super(TM2S, self).__init__()
        self.args = args

        image_embedding_size = self.args.IMAGE_EMBEDDING_SIZES[
            self.args.image_embeddings_type
        ]
        text_embedding_size = self.args.TEXT_EMBEDDING_SIZES[
            self.args.text_embeddings_type
        ]
        emotion_embedding_size = self.args.EMOTION_EMBEDDING_SIZES[
            self.args.emotion_embeddings_type
        ]
        if self.args.position_embeddings == "time2vec":
            self.position_embeddings = Time2Vec(args)
        elif self.args.position_embeddings == "learned":
            self.position_embeddings = nn.Parameter(
                torch.randn(
                    1,
                    self.args.window_size,
                    self.args.cross_encoder_args["embedding_size"],
                )
            )

        self.image_projection = torch.nn.Linear(
            image_embedding_size, self.args.cross_encoder_args["embedding_size"]
        )
        self.text_projection = torch.nn.Linear(
            text_embedding_size, self.args.cross_encoder_args["embedding_size"]
        )
        self.emotion_proj = nn.Embedding(
            emotion_embedding_size, self.args.cross_encoder_args["embedding_size"]
        )

        self.layers = torch.nn.ModuleList(
            [SCL(args) for _ in range(self.args.cross_encoder_args["n_layers"])]
        )

        self.final_transformer = torch.nn.TransformerEncoder(
            torch.nn.TransformerEncoderLayer(
                self.args.final_encoder_args["embedding_size"],
                self.args.final_encoder_args["n_heads"],
                activation="gelu",
                batch_first=True,
                norm_first=True, # True
                dropout=self.args.final_encoder_args["dropout_prob"],
                dim_feedforward=4 * self.args.final_encoder_args["embedding_size"],
            ),
            self.args.final_encoder_args["n_layers"],
        )
        
        self.output_classification = torch.nn.Linear(
            self.args.final_encoder_args["embedding_size"], 1
        )
        self.moodshift = MoodShift(self.args.final_encoder_args["embedding_size"], self.args.final_encoder_args["embedding_size"], self.args.final_encoder_args["embedding_size"])
        self.ln = torch.nn.Linear(self.args.final_encoder_args["embedding_size"],self.args.final_encoder_args["embedding_size"])
        self.ln_emo = torch.nn.Linear(2*self.args.final_encoder_args["embedding_size"],self.args.final_encoder_args["embedding_size"])

    def forward(self, batch):
        extended_image_attention_mask = (1.0 - batch["image_mask"]) * -10000.0
        extended_text_attention_mask = (1.0 - batch["text_mask"]) * -10000.0

        all_lang_feats = self.text_projection(batch["text_embeddings"])      
        all_visn_feats = self.image_projection(batch["image_embeddings"])       
        
        if self.args.position_embeddings == "time2vec":
            position_embeddings = self.position_embeddings[batch["time"]]
        elif self.args.position_embeddings == "learned":
            position_embeddings = self.position_embeddings
        else:
            position_embeddings = torch.zeros_like(all_lang_feats)
        
        # emotion_vector = torch.tensor(batch["emotion_embeddings"].argmax(dim=2), dtype = torch.int64)
        emotion_vector = batch["emotion_embeddings"].argmax(dim=2).clone().detach().to(torch.int64)
        emotion_vector = self.emotion_proj(emotion_vector)

        lang_feats = all_lang_feats + position_embeddings
        visn_feats = all_visn_feats + position_embeddings

        for layer_module in self.layers:
            lang_feats, visn_feats = layer_module(
                lang_feats,
                extended_text_attention_mask,
                visn_feats,
                extended_image_attention_mask,
            )
        
        cross_modal_vectors = lang_feats 
        final_vector = self.final_transformer(cross_modal_vectors)

        final_vector = torch.cat([final_vector, emotion_vector], dim = 2)
        final_vector = self.ln_emo(final_vector)
        # print("input size: ",batch["text_embeddings"].size(), batch["image_embeddings"].size())
        # print("Final_vector size: ",final_vector.size())
        hidden = self.moodshift.init_hidden(final_vector.size(0)).cuda()
        # print("Hidden size: ",hidden.size())
        for i in range(final_vector.size(1)):
            output, hidden = self.moodshift(final_vector[:,i], hidden)
            hidden = self.ln(hidden * position_embeddings[:,i])

        ssm = output
        output = self.output_classification(output)     
        output_proba = torch.sigmoid(output)

        return {"logits": output, "probas": output_proba, "cross": final_vector, "ssm": ssm}
