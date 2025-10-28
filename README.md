# Atividade Prática — Modelo de Câmera, Transformações e Reconstrução 3D

Este repositório reúne os experimentos que preparei para a disciplina de Computação Gráfica, ministrada pelo professor Edilson Lima. O objetivo foi demonstrar, de forma simples e visual, como o modelo geométrico de câmera, as transformações 3D e a visão estéreo se conectam no processo de reconstrução.

Autor: **Luis Guilherme Busaglo Lopes** — Matrícula: **20220086977**

## Estrutura dos scripts
- `modelagem_cubo.py`: mostra o cubo no espaço 3D, aplica a matriz da câmera e exibe a projeção perspectiva. Agora inclui uma variação animada da rotação em Z.
- `visao_estereo.py`: simula duas câmeras com baseline variável para visualizar a diferença de disparidade entre as projeções.
- `animacao_camera.py`: gera uma animação do ponto de vista da câmera girando ao redor do cubo.
- `desafios_camera.py`: reúne os desafios extras — variações de câmera, novos objetos 3D e uma estimativa simples de profundidade a partir da disparidade estéreo.

## Como executar
1. Crie (ou ative) um ambiente Python com `numpy` e `matplotlib` instalados.
2. Rode cada script com `python nome_do_arquivo.py`.
3. Os GIFs são salvos automaticamente na raiz do projeto e também são exibidas as janelas interativas do Matplotlib.

## Resultados
### Rotação da câmera
![Rotação da câmera](animacao_camera.gif)

### Cubo e projeção perspectiva
![Cubo e projeção perspectiva](modelagem_cubo.gif)

### Visão estéreo
![Visão estéreo](visao_estereo.gif)

### Variações de câmera e objetos extras
![Variações de câmera](camera_variacoes.gif)
![Objetos variados](objetos_variados.gif)

## Desafios sugeridos
- Alterar a posição e orientação da câmera para observar as mudanças nas projeções.
- Implementar rotações adicionais (eixo Y ou combinações) e comparar com os resultados atuais.
- Criar novos objetos 3D (pirâmide, esfera ou nuvem de pontos aleatória) para testar a pipeline.
- Utilizar as projeções estéreo para estimar a profundidade de forma aproximada.

Os quatro desafios agora estão implementados em `desafios_camera.py`. Rode `python desafios_camera.py` para gerar os novos GIFs na raiz do projeto.

Qualquer ajuste ou melhoria futura segue bem-vindo para a disciplina de Computação Gráfica. Bons estudos!
