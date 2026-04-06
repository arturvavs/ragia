# %%
import pandas as pd
import os
import re
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor

df = pd.read_csv('./data/nota_clinicas_EMI.csv', sep=',', encoding='latin1')

# %%
def preprocessar_texto(texto):
    if pd.isna(texto):
        return ''
    texto = str(texto).lower()
    texto = re.sub(r'[^a-záàâãéèêíïóôõöúçñ\s]', ' ', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    return texto

def limpar_html(texto):
    soup = BeautifulSoup(str(texto), "html.parser")
    texto_limpo = soup.get_text(separator=' ')
    texto_limpo = re.sub(r'\s+', ' ', texto_limpo).strip()
    return texto_limpo


# %%
df_200 = df.head(200)


df_200['DS_EVOLUCAO'] = df_200['DS_EVOLUCAO'].apply(limpar_html)#.apply(preprocessar_texto)


def criar_md(row):
    file_path = f'./data/{row.CD_EVOLUCAO}.md'
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(row.DS_EVOLUCAO)


with ThreadPoolExecutor(max_workers=8) as executor:
    executor.map(criar_md, df_200.itertuples())
