# Reconhecimento de Dígitos com PCA + Random Forest

Projeto de **Machine Learning** que utiliza o dataset **MNIST** para reconhecimento de dígitos manuscritos.  
O modelo aplica **PCA (Principal Component Analysis)** para redução de dimensionalidade e utiliza o **Random Forest** para classificação.

Além do treino/teste tradicional, o sistema permite que o usuário carregue uma imagem própria e veja como o modelo classifica.

---

## 🚀 Tecnologias Utilizadas

- [Python 3.13.3](https://www.python.org/)
- [scikit-learn](https://scikit-learn.org/stable/) → PCA, Random Forest, métricas
- [NumPy](https://numpy.org/) → manipulação numérica
- [Matplotlib](https://matplotlib.org/) → visualização de gráficos e imagens
- [OpenCV](https://opencv.org/) → pré-processamento de imagens externas
- [Tkinter](https://docs.python.org/3/library/tkinter.html) → seleção de arquivos via janela

---

## 📂 Estrutura do Projeto

📦 reconhecimento-digitos  
┣ 📂 img  
 ┃ ┗ 📜 Result.png # print da matriz de confusão (ou outro resultado)  
┣ 📜 README.md # Documentação  
┣ 📜 main.py # Código principal  
┣ 📜 requirements.txt # Dependências do projeto  
┗ 📜 .gitignore

---

## ⚙️ Como Executar

1. Clone este repositório:
   ```bash
   git clone https://github.com/LHenrique7/Reconhecimento-de-digitos-com-IA.git
   cd reconhecimento-digitos-com-IA
   ```
2. Crie um ambiente virtual e ative:

   ```bash
   python -m venv venv
   source venv/bin/activate   # Linux/Mac
   venv\Scripts\activate      # Windows
   ```

3. Instale as dependências:

   ```bash
   pip install -r requirements.txt
   ```

4. Execute o projeto:
   ```bash
   python main.py
   ```

---

## 🧪 Funcionalidades

✅ Treino do modelo Random Forest com o dataset MNIST  
✅ Aplicação de PCA (95% da variância preservada)  
✅ Exibição da matriz de confusão para avaliação do desempenho  
✅ Teste com imagens externas selecionadas pelo usuário

---

## 📊 Resultados

O modelo atinge boa acurácia no reconhecimento dos dígitos.
Exemplo de matriz de confusão:

![Matriz de Confusão](img/Result.png)

---

## 🎨 Teste com sua própria imagem

O sistema permite carregar imagens externas **(formatos .png, .jpg, .jpeg)**.

📌 **Requisitos da imagem:**

- Deve conter um único dígito manuscrito
- O programa ajusta automaticamente para 28x28 pixels em escala de cinza

**Exemplo de fluxo:**

    Deseja testar com uma imagem do seu computador? (s/n): s
    Predict do modelo:  [7]
    Resposta:  7
