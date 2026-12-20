# Como o assistente encontra uma resposta

[Voltar ao README](../README.md) · [Roteiro de demonstração](validacao.md)

Uma pessoa pergunta “Perdi a nota da viagem. Ainda posso pedir o dinheiro de volta?”. A política usa termos como *comprovante fiscal* e *reembolso*. Uma busca pela frase inteira poderia deixar passar justamente a seção que explica a exceção.

O assistente primeiro procura trechos com sentido próximo ao da pergunta. Em seguida, entrega esses trechos a um modelo de linguagem para redigir a resposta e indicar as fontes. Essa combinação se chama **RAG**, sigla em inglês para geração aumentada por recuperação. A vantagem para este projeto é poder atualizar uma política substituindo o PDF e reconstruindo a parte correspondente do índice, sem treinar o modelo novamente.

## Duas etapas, em momentos diferentes

```mermaid
flowchart TD
    subgraph A["Ao iniciar o servidor"]
        P["PDFs novos ou alterados"] --> T["Extração por página e seção"]
        T --> V["Vetorização local dos trechos"]
        V --> B[("Índice persistente no ChromaDB")]
    end
    subgraph C["A cada mensagem"]
        Q["Pergunta"] --> M["Resolver referências à conversa"]
        M --> R["Buscar até seis trechos"]
        R --> L["Gerar resposta e indicar fontes"]
        L --> F["Conferir referências e exibir no chat"]
    end
    B --> R
```

### 1. Preparar os documentos

O [leitor de PDFs](../src/ingestion.py) usa **PyMuPDF** para extrair o texto página por página. O código reconhece títulos e seções numeradas dos três documentos. Isso permite mostrar ao leitor exatamente onde procurar a regra.

O divisor de texto do **LangChain** separa seções longas em fragmentos, também chamados de *chunks*. Cada parte tem até 850 caracteres de corpo, com até 100 de sobreposição dentro do mesmo bloco. A sobreposição ajuda quando uma condição aparece logo depois da regra. O título e a seção são acrescentados depois do corte. O nome do arquivo e a página acompanham cada trecho como metadados.

O parâmetro `chunk_overlap=100` repete aproximadamente 100 caracteres entre dois chunks consecutivos. No projeto, isso evita que uma regra e sua exceção sejam separadas pelo corte. A repetição ocorre antes dos embeddings e aumenta a chance de a busca recuperar um fragmento com contexto suficiente.

O [modelo de busca](../src/embeddings.py) usa **Sentence Transformers** com `intfloat/multilingual-e5-small`. Ele representa cada trecho por uma lista de 384 números, chamada *embedding*. Textos com sentidos próximos tendem a ocupar posições próximas nesse espaço. O modelo é multilíngue e roda na CPU, o que permite processar os PDFs localmente sem uma chamada externa por fragmento.

O [ChromaDB](../src/vectorstore.py) guarda os textos, os vetores e os metadados em disco. O código calcula uma assinatura SHA-256 do conteúdo de cada PDF. O nome do arquivo, a assinatura e o modelo de busca identificam a versão indexada. Ao iniciar, o programa reaproveita versões conhecidas e remove registros obsoletos durante a sincronização. Se mudar a forma de dividir os textos, é preciso também trocar a versão da coleção para refazer o índice.

### 2. Responder à pergunta

1. **Interpretar a conversa.** O [fluxo de consulta](../src/rag.py) prioriza a última consulta e usa como apoio até duas consultas anteriores consecutivas com fontes em comum. Quando as fontes mudam por completo, os turnos antigos continuam visíveis, mas saem do contexto ativo. A primeira pergunta segue diretamente para a busca. Quando existe histórico, uma chamada ao modelo identifica se a mensagem faz sentido sozinha, se depende de uma referência anterior ou se pede esclarecimento. Perguntas independentes seguem sem alterações. Quando a pergunta omite o objeto e retoma uma interação, a busca se limita aos documentos citados na última resposta, se houver. Se o interpretador pedir esclarecimento e houver um único documento ativo, o sistema tenta consultar esse documento com a pergunta original antes de desistir. Se o usuário indicar outro assunto, a busca volta a considerar toda a base. As evidências vêm da busca atual.
2. **Encontrar passagens relevantes.** O mesmo modelo E5 vetoriza a pergunta. O ChromaDB usa um índice HNSW para procurar vetores próximos por distância de cosseno. Para expressões como “comprovante fiscal”, o [código de busca](../src/retriever.py) considera até 24 candidatos e prioriza até dois com pares de palavras coincidentes. O conjunto final tem até seis trechos.
3. **Redigir e citar.** O LangChain reúne a pergunta, a consulta interpretada e as passagens numeradas. Pelas [instruções do projeto](../src/prompts.py), o GPT-4o-mini deve preservar condições e exceções e indicar quais trechos sustentam o texto. A seleção das fontes e a redação acontecem na mesma chamada à API. A interpretação do histórico pode acrescentar uma chamada anterior.
4. **Conferir as referências.** O Pydantic define o formato esperado, com texto e uma lista de números. O Python remove referências repetidas e verifica se cada número pertence à busca. A [interface Streamlit](../app.py) obtém o arquivo e a página diretamente dos metadados. O leitor pode abrir o trecho original para conferir a interpretação.


## Por que estas tecnologias

| Escolha | Motivo no projeto |
|---|---|
| Python 3.12 | Atende à linguagem exigida pelo desafio e reúne as bibliotecas de documentos, busca e IA. |
| Streamlit | Oferece componentes de chat e sessão em Python, permitindo concentrar o trabalho na consulta documental. |
| PyMuPDF | Extrai o texto por página e permite preservar a origem de cada passagem. |
| LangChain | Organiza os prompts, conecta o modelo da OpenAI e fornece o divisor de texto. O controle da busca permanece explícito no código. |
| Sentence Transformers e E5 | Geram embeddings multilíngues na CPU. Essa etapa pode ser reutilizada localmente sem cobrar uma chamada de API por trecho. |
| ChromaDB | Armazena vetores, textos e páginas no computador, dispensando a configuração de um serviço externo para a demonstração. |
| GPT-4o-mini | Foi escolhido para interpretar perguntas e redigir respostas estruturadas por API, buscando equilibrar custo e tempo de resposta. |
| Pydantic | Define os campos e tipos esperados no retorno do modelo. |
| python-dotenv | Carrega a chave e o nome do modelo de um arquivo de configuração separado do código. |

O HNSW é o mecanismo de busca aproximada fornecido pelo ChromaDB. A distância de cosseno compara a direção dos vetores.

O cache mantém o modelo e o índice abertos enquanto o servidor está ativo. A persistência mantém os vetores no disco depois que ele é encerrado. Por isso, reiniciar o programa exige carregar as bibliotecas e o modelo na memória, mesmo quando nenhum PDF precisa ser vetorizado novamente.

## Quando a informação é insuficiente

Uma pergunta sobre o limite de combustível **por viagem** pode recuperar um trecho sobre controle **mensal**. A proximidade entre os textos ajuda a localizar o assunto, mas não autoriza converter uma medida na outra. Se faltar resposta ou as referências forem ausentes ou inválidas, o chat informa que não encontrou a informação.

O mesmo critério vale para todos os documentos. O código não escolhe uma política pelo nome do arquivo nem reserva respostas para perguntas da demonstração. Quando uma regra geral cobre um caso concreto, o modelo deve apresentar as condições que tornam essa regra aplicável.
