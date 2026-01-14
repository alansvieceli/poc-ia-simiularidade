# 📄 Comparação Semântica de PDFs

Este projeto implementa a **comparação semântica entre dois arquivos PDF**, utilizando **embeddings vetoriais** e **similaridade por cosseno**, com foco em **documentos estruturados** como **notas fiscais e recibos eletrônicos**.

O objetivo é responder, de forma progressiva e confiável:

* **Eles são parecidos?**
* **Onde diferem?**
* **O que mudou (em linguagem humana)?**

➡️ O projeto é **one-shot**: os PDFs são comparados **no momento da execução**, sem persistência em banco de dados.

---

## 🎯 Visão Geral das Abordagens

| Abordagem | Nome                    | Objetivo                                                  |
| --------- | ----------------------- | --------------------------------------------------------- |
| **1**     | Similaridade Global     | Verificar se dois PDFs são semanticamente parecidos       |
| **2**     | Similaridade por chunks | Identificar *onde* os documentos diferem (diff semântico) |
| **3**     | Similaridade + LLM      | Explicar *o que mudou* em linguagem natural               |

---

## 🧠 Conceitos Fundamentais

* A análise é baseada em **embeddings semânticos**
* O conteúdo textual importa, **não o layout**
* PDFs com o mesmo template podem parecer parecidos em nível global
* A granularidade aumenta a cada abordagem

---

# 🔹 Abordagem 1 — Similaridade Global

## 🎯 Objetivo

Responder à pergunta:

> **“Esses dois PDFs são semanticamente parecidos?”**

Indicada para:

* triagem inicial
* detecção de duplicidade
* identificar documentos do mesmo tipo/template

---

## ⚙️ Funcionamento Interno

1. Extração de texto do PDF
2. Divisão em chunks

   * **800 caracteres**
   * **overlap de 120**
3. Geração de embeddings por chunk
4. **Média dos embeddings** → 1 vetor por documento
5. **Cosine similarity** entre os documentos

---

## 📊 Interpretação do Score

| Score         | Interpretação                    |
| ------------- | -------------------------------- |
| `≥ 0.97`      | Muito parecido (quase duplicado) |
| `0.93 – 0.96` | Parecido                         |
| `< 0.93`      | Diferente / inconclusivo         |

> ⚠️ Em notas fiscais, thresholds precisam ser mais altos devido a textos de template.

---

## ▶️ Como Executar — Abordagem 1

```bash
python -m src.compare --a ./pdfs/a.pdf --b ./pdfs/b.pdf
```

Exemplo de saída:

```text
GLOBAL_SIMILARITY=0.8949 | CLASSIFICATION=DIFERENTE | MESSAGE=Os documentos são semanticamente diferentes em nível global.
```

---

# 🔹 Abordagem 2 — Similaridade por chunks (Diff Semântico)

## 🎯 Objetivo

Responder à pergunta:

> **“Quais partes desses documentos são iguais, alteradas ou inexistentes?”**

Essencial para:

* notas fiscais com mesmo template
* valores ou datas alteradas
* detectar diferenças reais de conteúdo

---

## ⚙️ Funcionamento Interno

* Chunking: **800 / 120**
* Embedding por chunk
* Comparação **A → B** e **B → A**
* Cada chunk recebe:

  * score
  * label

### Classificação

| Score         | Label               |
| ------------- | ------------------- |
| `≥ 0.85`      | EQUIVALENTE         |
| `0.65 – 0.85` | ALTERADO            |
| `< 0.65`      | SEM_CORRESPONDÊNCIA |

---

## ▶️ Como Executar — Abordagem 2

```bash
python -m src.compare_chunks --a ./pdfs/a.pdf --b ./pdfs/b.pdf
```

Saída (resumo):

```json
{
  "A→B": {
    "EQUIVALENTE": 8,
    "ALTERADO": 4,
    "SEM_CORRESPONDENCIA": 2
  },
  "B→A": {
    "EQUIVALENTE": 7,
    "ALTERADO": 5,
    "SEM_CORRESPONDENCIA": 1
  }
}
```

### Gerar relatório detalhado

```bash
python -m src.compare_chunks --a ./pdfs/a.pdf --b ./pdfs/b.pdf --out report.json
```

---

# 🔹 Abordagem 3 — Similaridade por chunks + LLM (Explicável)

## 🎯 Objetivo

Responder à pergunta:

> **“O que mudou entre esses documentos?”**

A explicação:

* usa **somente os chunks divergentes**
* não inventa informações
* aponta limitações quando os trechos não são suficientes

---

## ⚙️ Funcionamento Interno

1. Executa a **Abordagem 2**
2. Seleciona apenas:

   * chunks ALTERADOS
   * chunks SEM_CORRESPONDÊNCIA
3. Envia esses trechos para a LLM
4. Gera explicação estruturada

---

## ▶️ Como Executar — Abordagem 3

```bash
python -m src.compare_explain --a ./pdfs/a.pdf --b ./pdfs/b.pdf --json
```

Salvar resultado completo:

```bash
python -m src.compare_explain --a ./pdfs/a.pdf --b ./pdfs/b.pdf --out result.json
```

Exemplo de retorno da LLM:

```json
{
  "conclusion": "Diferentes",
  "high_level": "Os documentos possuem o mesmo template, porém apresentam diferenças relevantes.",
  "key_differences": [
    {
      "what_changed": "Valor total",
      "direction": "A→B",
      "evidence": "Trecho indica valor total diferente."
    }
  ],
  "limits": [
    "Nem todos os valores puderam ser confirmados pelos trechos fornecidos."
  ]
}
```

---

## 🚫 O que o projeto **não faz**

* ❌ OCR (PDF imagem)
* ❌ Comparação visual / layout
* ❌ Persistência em banco de dados
* ❌ Busca semântica ou chat

---

## 🧰 Tecnologias Utilizadas

* **Python**
* **LangChain**
* **OpenAI ou Gemini**
* **NumPy**
* **PyPDFLoader**

---

## 📦 Instalação

```bash
pip install -r requirements.txt
```

---

## 🔐 Configuração do Ambiente

### OpenAI

```env
ACTIVE_PROVIDER=openai
OPENAI_API_KEY=...
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_CHAT_MODEL=gpt-4o-mini
```

### Gemini

```env
ACTIVE_PROVIDER=gemini
GOOGLE_API_KEY=...
GOOGLE_EMBEDDING_MODEL=models/embedding-001
GOOGLE_CHAT_MODEL=gemini-1.5-flash
```

---

## 📌 Conclusão

* **Abordagem 1** → *“é parecido?”*
* **Abordagem 2** → *“onde mudou?”*
* **Abordagem 3** → *“o que mudou?”*

Juntas, essas abordagens cobrem **quase todo o problema real** de comparação de notas fiscais e recibos, de forma **determinística, explicável e sem dependência de banco de dados**.
