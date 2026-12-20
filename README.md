# Assistente Agricopel

## O que você precisa

- Python 3.12 e acesso à internet para instalar as bibliotecas e baixar o modelo de busca na primeira execução.
- Uma chave da API da OpenAI com acesso ao modelo configurado. O padrão é `gpt-4o-mini`. As consultas podem gerar cobrança na conta associada à chave.
- Os três PDFs incluídos em [data/documents](data/documents). O programa cria o banco de busca localmente.

## Instalação no Windows

Abra o PowerShell na pasta que contém `app.py` e `requirements.txt`.

### 1. Crie o ambiente e instale as dependências

O ambiente virtual mantém as bibliotecas deste projeto separadas das demais instalações de Python no computador.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Faça essa instalação uma vez por ambiente. Os comandos usam diretamente o Python da pasta `.venv`, sem precisar ativá-la.

### 2. Configure a chave da OpenAI

Na mesma pasta do projeto, execute:

```powershell
Copy-Item .env.example .env
notepad .env
```

O primeiro comando cria o arquivo `.env` a partir do modelo. O segundo abre esse arquivo no Bloco de Notas.

Dentro do `.env`, substitua `COLE_SUA_CHAVE_AQUI` pela sua chave real:

```dotenv
OPENAI_API_KEY=COLE_SUA_CHAVE_AQUI
OPENAI_MODEL=gpt-4o-mini
```

Exemplo de preenchimento:

```dotenv
OPENAI_API_KEY=sk-sua-chave-real
OPENAI_MODEL=gpt-4o-mini
```

Salve o arquivo e reinicie o Streamlit. O arquivo `.env` é local e não deve ser enviado ao GitHub. O repositório contém somente [.env.example](.env.example), que não possui uma chave válida.

### 3. Inicie o chat

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

O chat abre no navegador. Se a aba não abrir, acesse [localhost:8501](http://localhost:8501) ou a porta indicada pelo Streamlit. Mantenha o terminal aberto durante o uso. Para encerrar, pressione `Ctrl+C`. Nas próximas vezes, basta repetir o comando desta etapa.

No PyCharm, outra opção é escolher `.venv\Scripts\python.exe` como interpretador do projeto e executar [app.py](app.py).

## Primeira consulta

Quando aparecer o campo **Digite sua pergunta**, experimente perguntar “Qual é o prazo para solicitar férias?”. Depois, na mesma conversa, pergunte “Quem precisa aprovar?”.

- **Fonte** abre o trecho usado na resposta, com o nome do PDF e a página. O número da fonte identifica o trecho naquela busca. Por isso, duas fontes podem apontar para a mesma página.
- **Detalhes da busca** mostra a consulta interpretada, os trechos recuperados, o modelo e o tempo da consulta. A pontuação de cosseno mede proximidade entre textos. Ela não representa uma porcentagem de acerto.
- **Limpar conversa** apaga o histórico da sessão e permite começar outro assunto sem carregar o contexto anterior.

## O que fica no computador

O sistema lê os PDFs e cria o índice de busca em `data/chroma/`. Ao reiniciar, carrega o modelo na memória e verifica quais arquivos mudaram. Os trechos de documentos inalterados são reutilizados. A primeira abertura costuma demorar mais por causa do download e da criação do índice.

A API da OpenAI recebe a pergunta, a consulta interpretada e os trechos recuperados. Quando há histórico, a aplicação envia até três interações anteriores em uma chamada adicional para interpretar a mensagem atual. Evite inserir dados pessoais ou informações confidenciais durante a demonstração.

## Se algo não funcionar

| Sintoma | O que conferir |
|---|---|
| O comando `py -3.12` não é reconhecido | Confira se o Python 3.12 e o inicializador do Python estão instalados. Se `python --version` indicar 3.12, use `python -m venv .venv`. |
| O chat pede a chave | Confira se o arquivo se chama `.env`, sem a extensão `.txt`, e está ao lado de `app.py`. Reinicie o servidor depois de salvar. |
| A inicialização falha | Verifique se os três PDFs estão na pasta indicada e se a rede permite o download do modelo. Consulte a mensagem no terminal antes de tentar novamente. |
| O chat abre, mas a consulta falha | Confira a conexão, a chave e o acesso da conta ao modelo configurado. O terminal registra o erro técnico. |
| O documento mudou, mas a resposta continua antiga | Encerre o servidor com `Ctrl+C` e inicie novamente para sincronizar o índice. |

## Organização do código

| Arquivo | Responsabilidade |
|---|---|
| [app.py](app.py) | Interface, inicialização e histórico da sessão |
| [config.py](src/config.py) | Caminhos, modelo e configurações |
| [ingestion.py](src/ingestion.py) | Leitura e divisão dos PDFs |
| [embeddings.py](src/embeddings.py) | Representação numérica de textos |
| [vectorstore.py](src/vectorstore.py) | Armazenamento e atualização do índice |
| [retriever.py](src/retriever.py) | Recuperação e ordenação dos trechos |
| [prompts.py](src/prompts.py) | Instruções de interpretação e resposta |
| [rag.py](src/rag.py) | Contexto da conversa e fluxo de consulta |

As versões das dependências diretas estão fixadas em [requirements.txt](requirements.txt). A documentação descreve a implementação atual. O [roteiro de demonstração](docs/validacao.md) apresenta as respostas esperadas com base nos PDFs.
