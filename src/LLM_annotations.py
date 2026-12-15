import os
import torch

import pandas as pd

from tqdm import tqdm
from pathlib import Path

from transformers import pipeline
from transformers import GenerationConfig, AutoModelForCausalLM, AutoTokenizer, pipeline

import LLM_prompts


def load_model(modality):

    if modality == "haptic":
        model = "Qwen/Qwen2.5-32B-Instruct"
    
    elif modality == "auditory":
        model = "google/gemma-4-12B-it"

    elif modality == "visual":
        model = "google/gemma-4-26B-A4B-it"

    pipe = pipeline(
    "text-generation",
    model=model,
    model_kwargs={
       "quantization_config": {"load_in_8bit": True}
       },
    #local_files_only= True,
    )

    pipe._preprocess_params.pop("local_files_only", None)
    pipe._forward_params.pop("local_files_only", None)

    pipe.generation_config = GenerationConfig(
        max_new_tokens=50,
        do_sample=False,
    )

    return pipe

def make_user_prompt(modality, sentence):

    if modality == "auditory":

        user_prompt = f"""Classify the following sentence to whether it mentions a sound:
    
        Text:
        “{sentence}”"""

    elif modality == "olfactory": 

        user_prompt = f"""Classify the following sentence whether it includes an explicit smell or someone actively smelling something. Only answer with JA or NEIN, nothing else:
    
        Text:
        “{sentence}”"""

    elif modality == "haptic": 

        user_prompt = f"""Classify the following sentence to whether it contains any object that can be touched:

        Text:
        “{sentence}”"""

    elif modality == "visual": 

        user_prompt = f"""Classify the following sentence to whether its content can be seen. Only answer with JA or NEIN, nothing else:

        Text:
        “{sentence}”"""
            
    return user_prompt


def generate_prompt(sentence, modality):

    if modality == "visual":
        system_prompt = LLM_prompts.system_prompt_visual
    elif modality == "haptic":
        system_prompt = LLM_prompts.system_prompt_haptic
    elif modality == "auditory":
        system_prompt = LLM_prompts.system_prompt_auditory
    
    return [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": make_user_prompt(modality, sentence)},
]


def predict_hf(pipe, sentence, modality):
    """Prediction Function"""
    prompt = generate_prompt(sentence, modality)

    prediction = pipe(
        prompt,
        max_new_tokens=5,
        do_sample=False,
        top_k=None,
        top_p=None,
        temperature=None,
        return_full_text=False)

    prediction = prediction[0]["generated_text"]

    return prediction

def annotate_modality(pipe, df, modality, filename, save_every=200):

    results = []

    for i, (index, row) in enumerate(tqdm(df.iterrows(), total=len(df)), start=1):
        sentence = row['sentence']
        sentence = sentence.replace("\n", "")
        pred = predict_hf(pipe, sentence, modality)
        results.append(pred)

        # Zwischenspeicherung alle `save_every` Iterationen
        if i % save_every == 0:
            temp_df = df.copy()
            # Noch nicht bearbeitete Zeilen mit None auffüllen
            temp_df[modality] = results + [None] * (len(df) - len(results))
            temp_df.to_csv(filename, index=False)

    df[modality] = results

    torch.cuda.empty_cache()

    df[modality] = df[modality].astype(str).str.upper().apply(
        lambda x: 1 if "JA" in x else 0 if "NEIN" in x else None
    )

    # final save
    df.to_csv(filename, index=False)

    return df



MODALITY = "visual"
MODE = "guideline_dev_annotations" # annotation



pipe = load_model(MODALITY)
sentences = pd.read_excel("guideline_development_set.xlsx")
filename = f"_data/annotations_{MODE}_{MODALITY}.csv"
annotated_df = annotate_modality(pipe, sentences, MODALITY, filename)