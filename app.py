import base64
import os
import io

import pandas as pd
import streamlit as st
import tensorflow as tf
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw, QED
import streamlit.components.v1 as components
import py3Dmol

from configs.default_config import TrainConfig
from models.diffusion_denoiser import DiffusionDenoiser
from training.dataset import load_smiles, build_tokenizer
from training.trainer import DiffusionTrainer
from utils.tokenizer import SmilesTokenizer
from utils.export_3d import get_3d_mol_block

st.set_page_config(page_title="De Novo Drug Design (DDPM)", layout="wide")

@st.cache_resource
def load_trainer():
    cfg = TrainConfig()
    # Load tokenizer from saved vocab.json
    tokenizer = SmilesTokenizer.load(cfg.vocab_path)
    trainer = DiffusionTrainer(cfg, tokenizer)
    
    weights_path = cfg.checkpoint_dir / "latest.weights.h5"
    if weights_path.exists():
        # Build the model by passing dummy data
        dummy_x = tf.zeros([1, trainer.seq_len, trainer.vocab_size])
        dummy_t = tf.zeros([1], dtype=tf.int32)
        trainer.model(dummy_x, dummy_t)
        
        trainer.model.load_weights(str(weights_path))
    return trainer

def make_3d_viewer(mol_block: str):
    viewer = py3Dmol.view(width=400, height=300)
    viewer.addModel(mol_block, "mol")
    viewer.setStyle({"stick": {}, "sphere": {"radius": 0.3}})
    viewer.zoomTo()
    return viewer

def main():
    st.title("🧬 De Novo Drug Design via DDPM")
    st.markdown("Generate novel molecular structures using Denoising Diffusion Probabilistic Models.")

    trainer = load_trainer()

    st.sidebar.header("Generation Settings")
    sample_count = st.sidebar.slider("Molecules to Generate", 1, 50, 10)
    temperature = st.sidebar.slider("Temperature", 0.5, 2.0, 0.9, 0.1)
    
    # Overwrite config for faster Web UI responsiveness
    trainer.cfg.sample_temperature = temperature
    trainer.cfg.sample_batch_size = max(128, sample_count * 5) # Generate a lot of raw candidates since validity is <1%
    trainer.cfg.sample_attempts = 4 # Give it a few tries

    if st.sidebar.button("Generate Drugs", type="primary"):
        with st.spinner(f"Generating {sample_count} molecules using reverse diffusion..."):
            valid_smiles = trainer.sample(sample_count)

            if not valid_smiles:
                st.error("Model failed to generate any valid molecules. Try increasing temperature or attempts.")
                return

            st.success(f"Successfully generated {len(valid_smiles)} valid unique molecules!")
            
            # Prepare properties list
            properties_data = []

            for i, smiles in enumerate(valid_smiles):
                mol = Chem.MolFromSmiles(smiles)
                if not mol: continue
                
                qed_score = QED.qed(mol)
                logp = Descriptors.MolLogP(mol)
                mw = Descriptors.MolWt(mol)
                
                properties_data.append({
                    "SMILES": smiles,
                    "QED": round(qed_score, 4),
                    "LogP": round(logp, 4),
                    "MW": round(mw, 4)
                })

                st.markdown("---")
                cols = st.columns([1, 1, 2])
                
                with cols[0]:
                    st.write("**2D Structure**")
                    img = Draw.MolToImage(mol, size=(300, 300))
                    st.image(img)
                
                with cols[1]:
                    st.write("**Properties**")
                    st.metric("QED", round(qed_score, 3))
                    st.metric("LogP", round(logp, 2))
                    st.metric("Molecular Weight", f"{round(mw, 1)} Da")
                
                with cols[2]:
                    st.write("**3D Conformer**")
                    mol_block = get_3d_mol_block(smiles)
                    if mol_block:
                        viewer = make_3d_viewer(mol_block)
                        components.html(viewer._make_html(), height=300, width=400)
                    else:
                        st.warning("Failed to generate 3D conformer.")

            st.markdown("### Metrics Summary")
            st.dataframe(pd.DataFrame(properties_data), use_container_width=True)

if __name__ == "__main__":
    main()
