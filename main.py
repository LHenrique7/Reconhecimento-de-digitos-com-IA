import matplotlib.pyplot as plt                                             # Para exibir gráficos e imagens
import numpy as np                                                          # Para manipulação das imagens
import cv2                                                                  # Para abrir a imagem do usuário    
from sklearn.datasets import fetch_openml                                   # Para baixar o banco MNIST
from sklearn.model_selection import train_test_split                        # Para separar o que é teste e o que é treino
from sklearn.decomposition import PCA                                       # Para redução da dimensionalidade dos dados
from sklearn.ensemble import RandomForestClassifier                         # Importando o modelo random forest
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay        # Importando as métricas para visualização de resultados
from tkinter import Tk, filedialog                                          # Importando a janela de seleção de arquivo

# 1. Baixando o banco
mnist = fetch_openml('mnist_784', version = 1)

# 2. Guardando os dados
X = mnist.data.astype('float32').to_numpy() # imagens (28x28 = 784 pixels)
y = mnist.target.astype('int')              # rótulos (dígitos de 0 a 9) 

# 3. Normalizando os dados
X = X / 255.0 # Escala de pixel (0 - 255) para 0-1

# 4. Aplicação do PCA
pca = PCA(n_components = 0.95)    # n_components é o quanto da informação original manter depois do PCA (95%)
X_pca = pca.fit_transform(X)

# 5. Separando treino e teste 
X_train, x_test, Y_train, y_test = train_test_split(
    X_pca, y, test_size = 10000, random_state = 1, stratify = y
) 

# test_size se refere ao número de imagens que vão ser de teste
# random_state para que sempre que o codigo rodar tenha a mesma separação entre as imagens
# stratify serve para separar as imagens de uma maneira proporcional, ter varios números no teste

# 6. Exibindo os tamanhos dos vetores 
print('X_train: ', X_train.shape)
print('Y_train: ', len(Y_train))
print('X_test:  ', x_test.shape)
print('Y_test:  ', len(y_test))

# 7. Definindo RF
modeloRF = RandomForestClassifier(
    n_estimators=100,         # Numero de árvores de decisão
    random_state=1,           # Mesma coisa da separação das imagens só que para as  árvores
    n_jobs=-1                 # Usa todos os núcleos disponíveis para acelerar o treino
)

# 8. Treina e Testa o Modelo
modeloRF.fit(X_train, Y_train)
resultado = modeloRF.predict(x_test)

# 9. Avaliação e matriz de Confusão
cm = confusion_matrix(y_test, resultado)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap=plt.cm.Blues)
plt.title("Matriz de Confusão - Modelo Random Forest")
plt.show()

# 10. Teste com imagem do usuário

# ---------- FUNÇÃO PARA PRÉ-PROCESSAR IMAGEM ----------
def preprocessar_imagem_usuario(caminho_imagem):
    # Lê em escala de cinza
    imagem = cv2.imread(caminho_imagem, cv2.IMREAD_GRAYSCALE)

    # Redimensiona para 28x28
    imagem_redimensionada = cv2.resize(imagem, (28, 28), interpolation=cv2.INTER_AREA)

    # Inverte se fundo for claro
    if np.mean(imagem_redimensionada) > 127:
        imagem_redimensionada = cv2.bitwise_not(imagem_redimensionada)

    # Normaliza e flatten
    imagem_normalizada = imagem_redimensionada / 255.0
    imagem_flatten = imagem_normalizada.flatten().reshape(1, -1)

    return imagem_redimensionada, imagem_flatten


# ---------- TESTE ----------
while True:
    resposta = input("\nDeseja testar com uma imagem do seu computador? (s/n): ")

    if resposta.lower() in ['s', 'sim']:
        # Abre a janela de seleção de arquivo
        Tk().withdraw()
        caminho_imagem = filedialog.askopenfilename(
            title="Selecione uma imagem",
            filetypes=[("Imagens", "*.png *.jpg *.jpeg")]
        )

        # Verifica se alguma imagem foi selecionada
        if caminho_imagem:
            # Pré-processamento
            imagem_original_28x, array_imagem_carregada = preprocessar_imagem_usuario(caminho_imagem)
            print('array_imagem_carregada:', array_imagem_carregada.shape)

            # Aplica o PCA
            imagem_pca = pca.transform(array_imagem_carregada)
            print('imagem_pca:', imagem_pca.shape)

            # Predição
            predict = modeloRF.predict(imagem_pca)
            print("O modelo já tomou a decisão!")

            # Entrada do usuário
            while True:
                numero = input("Qual o número referente à imagem carregada? ")
                try:
                    rotulo = int(numero)
                    break
                except ValueError:
                    print("Entrada inválida! Isso não é um número inteiro.")

            # Resultado
            print("\nPredict do modelo: ", predict)
            print("Resposta: ", rotulo)
            plt.imshow(imagem_original_28x, cmap='gray')
            plt.title("Imagem carregada (após pré-processamento)")
            plt.show()
        else:
            print("Nenhuma imagem carregada!")
            break
    elif resposta.lower() in ['n', 'não', 'nao']:
        print("Ok, nenhuma imagem será carregada!")
        break
    else:
        print("Entrada inválida! Digite 's/sim' ou 'n/não'.")