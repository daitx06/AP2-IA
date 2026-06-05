import pygame
import math
import random
import numpy as np
import json
import os

# Parâmetros de evolução controlados dinamicamente
populacao_tamanho = 50  
taxa_mutacao = 0.05    
ELITISMO_CONTAGEM = 2

LARGURA, ALTURA = 1200, 800
FPS = 60

COR_FUNDO = (30, 30, 30)
COR_PAREDE = (200, 50, 50)
COR_CARRO = (120, 120, 120)
COR_MELHOR = (50, 255, 50)
COR_TEXTO = (255, 255, 255)

pygame.init()
tela = pygame.display.set_mode((LARGURA, ALTURA))
pygame.display.set_caption("IA Dirigindo com Algoritmos Genéticos")
relogio = pygame.time.Clock()
fonte = pygame.font.SysFont("Arial", 18)

# -------------------------------------------------------------
# 1. REDE NEURAL (Processa sensores e dita aceleração/direção)
# -------------------------------------------------------------
class RedeNeural:
    def __init__(self, tam_entrada=6, tam_oculta=6, tam_saida=2, pesos=None):
        self.tam_entrada = tam_entrada
        self.tam_oculta = tam_oculta
        self.tam_saida = tam_saida
        
        if pesos is not None:
            self.w1, self.b1, self.w2, self.b2 = pesos
        else:
            self.w1 = np.random.uniform(-1, 1, (tam_entrada, tam_oculta))
            self.b1 = np.random.uniform(-1, 1, (1, tam_oculta))
            self.w2 = np.random.uniform(-1, 1, (tam_oculta, tam_saida))
            self.b2 = np.random.uniform(-1, 1, (1, tam_saida))

    def relu(self, x):
        return np.maximum(0, x)

    def tanh(self, x):
        return np.tanh(x)

    def prever(self, entradas):
        x = np.array(entradas).reshape(1, -1)
        camada_oculta = self.relu(np.dot(x, self.w1) + self.b1)
        saida = self.tanh(np.dot(camada_oculta, self.w2) + self.b2)
        return saida[0]

    def obter_dna(self):
        return [self.w1.tolist(), self.b1.tolist(), self.w2.tolist(), self.b2.tolist()]

    @staticmethod
    def criar_do_dna(dna, tam_entrada=6, tam_oculta=6, tam_saida=2):
        pesos = [np.array(dna[0]), np.array(dna[1]), np.array(dna[2]), np.array(dna[3])]
        return RedeNeural(tam_entrada, tam_oculta, tam_saida, pesos)


# -------------------------------------------------------------
# 2. CARRO (Física de movimento, colisões e cálculo de fitness)
# -------------------------------------------------------------
class Carro:
    def __init__(self, x, y, cerebro=None):
        self.x = x
        self.y = y
        self.angulo = 0 
        self.velocidade = 2.0 
        self.max_velocidade = 5
        self.largura = 30
        self.altura = 16
        
        self.vivo = True
        self.fitness = 0
        self.distancia_percorrida = 0
        self.tempo_vida = 0
        self.proximo_checkpoint = 0
        
        self.cerebro = cerebro if cerebro else RedeNeural()
        
        self.angulos_sensores = [-90, -45, 0, 45, 90]
        self.leitures_sensores = [0.0, 0.0, 0.0, 0.0, 0.0]
        self.alcance_sensor = 150

    def atualizar(self, paredes):
        if not self.vivo: return

        self.tempo_vida += 1
        self.atualizar_sensores(paredes)
        
        entradas = self.leitures_sensores + [self.velocidade / self.max_velocidade]
        saida = self.cerebro.prever(entradas)
        
        aceleracao = saida[0]
        direcao = saida[1]
        
        self.velocidade += aceleracao * 0.2
        self.velocidade = max(-self.max_velocidade/2, min(self.max_velocidade, self.velocidade))
        self.angulo += direcao * 4
        
        rad = math.radians(self.angulo)
        self.x += self.velocidade * math.cos(rad)
        self.y -= self.velocidade * math.sin(rad)
        
        if self.velocidade > 0.5:
            self.distancia_percorrida += self.velocidade
        else:
            self.fitness -= 0.1
            
        if self.verificar_colisao(paredes) or self.tempo_vida > 1000:
            self.vivo = False
            self.fitness *= 0.5 

    def atualizar_sensores(self, paredes):
        for i, ang_relativo in enumerate(self.angulos_sensores):
            ang_total = math.radians(self.angulo + ang_relativo)
            x1, y1 = self.x, self.y
            x2 = x1 + self.alcance_sensor * math.cos(ang_total)
            y2 = y1 - self.alcance_sensor * math.sin(ang_total)
            
            dist_minima = self.alcance_sensor
            for parede in paredes:
                ponto = self.intersecao_linhas(x1, y1, x2, y2, *parede)
                if ponto:
                    dist = math.hypot(ponto[0] - x1, ponto[1] - y1)
                    if dist < dist_minima:
                        dist_minima = dist
                        
            self.leitures_sensores[i] = dist_minima / self.alcance_sensor

    def verificar_colisao(self, paredes):
        raio_colisao = self.altura / 2
        for parede in paredes:
            if self.dist_ponto_segmento(self.x, self.y, *parede) < raio_colisao:
                return True
        return False

    def intersecao_linhas(self, x1, y1, x2, y2, x3, y3, x4, y4):
        den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if den == 0: return None
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
        u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / den
        if 0 <= t <= 1 and 0 <= u <= 1:
            return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
        return None

    def dist_ponto_segmento(self, px, py, x1, y1, x2, y2):
        dx, dy = x2 - x1, y2 - y1
        if dx == 0 and dy == 0: return math.hypot(px - x1, py - y1)
        t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)
        t = max(0, min(1, t))
        return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))

    def desenhar(self, superfice, eh_melhor=False):
        if not self.vivo: return
        
        # Desenha as linhas dos sensores apenas para o melhor carro atual
        if eh_melhor:
            for i, ang_relativo in enumerate(self.angulos_sensores):
                ang_total = math.radians(self.angulo + ang_relativo)
                dist = self.leitures_sensores[i] * self.alcance_sensor
                x2 = self.x + dist * math.cos(ang_total)
                y2 = self.y - dist * math.sin(ang_total)
                pygame.draw.line(superfice, (0, 200, 0), (self.x, self.y), (x2, y2), 1)

        # Cria a superfície do carro com suporte a canal Alpha (Transparência)
        surf_carro = pygame.Surface((self.largura, self.altura), pygame.SRCALPHA)
        
        if eh_melhor:
            # O melhor carro fica 100% visível (Opacidade: 255) e Verde
            pygame.draw.rect(surf_carro, COR_MELHOR, (0, 0, self.largura, self.altura))
            pygame.draw.rect(surf_carro, (255, 255, 255), (self.largura - 6, 0, 6, self.altura))
        else:
            # Os demais carros ficam Azuis e bem transparentes (Opacidade: 50 de 255)
            cor_transparente = (COR_CARRO[0], COR_CARRO[1], COR_CARRO[2], 50)
            frente_transparente = (255, 255, 255, 50)
            pygame.draw.rect(surf_carro, cor_transparente, (0, 0, self.largura, self.altura))
            pygame.draw.rect(surf_carro, frente_transparente, (self.largura - 6, 0, 6, self.altura))
        
        # Rotaciona a superfície inteira do carro preservando a transparência
        surf_rotacionada = pygame.transform.rotate(surf_carro, self.angulo)
        novo_retangulo = surf_rotacionada.get_rect(center=(self.x, self.y))
        
        # Desenha na tela principal
        superfice.blit(surf_rotacionada, novo_retangulo.topleft)

# -------------------------------------------------------------
# 3. ALGORITMO GENÉTICO (Seleção, Cruzamento e Mutação)
# -------------------------------------------------------------
def crossover(pai_a, pai_b):
    dna_a = pai_a.cerebro.obter_dna()
    dna_b = pai_b.cerebro.obter_dna()
    novo_dna = []
    for camada_a, camada_b in zip(dna_a, dna_b):
        arr_a = np.array(camada_a)
        arr_b = np.array(camada_b)
        mascara = np.random.randint(0, 2, size=arr_a.shape).astype(bool)
        filho_camada = np.where(mascara, arr_a, arr_b)
        novo_dna.append(filho_camada.tolist())
    return RedeNeural.criar_do_dna(novo_dna)

def mutar(cerebro):
    dna = cerebro.obter_dna()
    dna_mutado = []
    for camada in dna:
        arr = np.array(camada)
        mascara_mutacao = np.random.rand(*arr.shape) < taxa_mutacao
        ruido = np.random.normal(0, 0.2, size=arr.shape)
        arr[mascara_mutacao] += ruido[mascara_mutacao]
        dna_mutado.append(arr.tolist())
    return RedeNeural.criar_do_dna(dna_mutado)

def evoluir_populacao(populacao_antiga, p_inicial_x, p_inicial_y):
    populacao_antiga.sort(key=lambda x: x.fitness, reverse=True)
    nova_geracao = []
    
    for i in range(ELITISMO_CONTAGEM):
        nova_geracao.append(Carro(p_inicial_x, p_inicial_y, populacao_antiga[i].cerebro))
        
    def selecao_torneio():
        amostra = random.sample(populacao_antiga, min(5, len(populacao_antiga)))
        return max(amostra, key=lambda x: x.fitness)

    while len(nova_geracao) < populacao_tamanho:
        pai_1 = selecao_torneio()
        pai_2 = selecao_torneio()
        c_filho = mutar(crossover(pai_1, pai_2))
        nova_geracao.append(Carro(p_inicial_x, p_inicial_y, c_filho))
        
    return nova_geracao

# -------------------------------------------------------------
# 4. MAPEAMENTO GEOMÉTRICO DAS PISTAS
# -------------------------------------------------------------
def obter_dados_pistas():
# PISTA 1: Oval Arredondada (Aproximação por Diagonais Suaves)
    pista_1_paredes = [
        # --- PAREDES EXTERNAS ---
        (250, 100, 950, 100),   # Reta Superior
        (950, 100, 1100, 250),  # Curva Topo Direita (Diagonal)
        (1100, 250, 1100, 550), # Reta Lateral Direita
        (1100, 550, 950, 700),  # Curva Base Direita (Diagonal)
        (950, 700, 250, 700),   # Reta Inferior
        (250, 700, 100, 550),   # Curva Base Esquerda (Diagonal)
        (100, 550, 100, 250),   # Reta Lateral Esquerda
        (100, 250, 250, 100),   # Curva Topo Esquerda (Diagonal)

        # --- PAREDES INTERNAS (O Miolo Central) ---
        (350, 250, 850, 250),   # Reta Superior Interna
        (850, 250, 950, 350),   # Curva Topo Direita Interna
        (950, 350, 950, 450),   # Reta Lateral Direita Interna
        (950, 450, 850, 550),   # Curva Base Direita Interna
        (850, 550, 350, 550),   # Reta Inferior Interna
        (350, 550, 250, 450),   # Curva Base Esquerda Interna
        (250, 450, 250, 350),   # Reta Lateral Esquerda Interna
        (250, 350, 350, 250)    # Curva Topo Esquerda Interna
    ]
    
    # Checkpoints reposicionados para o novo traçado fluido
    pista_1_checkpoints = [
        (450, 100, 450, 250),   # Saída da largada
        (750, 100, 750, 250),   # Antes da primeira curva
        (1100, 400, 950, 400),  # Reta vertical direita
        (750, 700, 750, 550),   # Reta de baixo vindo
        (450, 700, 450, 550),   # Reta de baixo indo
        (100, 400, 250, 400)    # Subindo a reta esquerda de volta
    ]
    
    pista_2_paredes = [
        (50, 400, 300, 150), (300, 150, 600, 150), (600, 150, 900, 350), (900, 350, 1150, 350),
        (1150, 350, 1150, 750), (1150, 750, 50, 750), (50, 750, 50, 400),
        (180, 430, 350, 300), (350, 300, 580, 300), (580, 300, 800, 480), (800, 480, 1020, 480),
        (1020, 480, 1020, 630), (1020, 630, 180, 630), (180, 630, 180, 430)
    ]
    pista_2_checkpoints = [
        (50, 400, 180, 430), (300, 150, 350, 300), (600, 150, 580, 300),
        (900, 350, 800, 480), (1150, 550, 1020, 550), (600, 750, 600, 630)
    ]

    pista_3_paredes = [
        (100, 100, 1100, 100), (1100, 100, 1100, 700), (1100, 700, 100, 700), (100, 700, 100, 100),
        (250, 250, 950, 250), (950, 250, 950, 550), (950, 550, 250, 550), (250, 550, 250, 250),
        (400, 100, 400, 200), (700, 250, 700, 150), (950, 100, 950, 180), (1050, 450, 1000, 450),
        (1030, 600, 1100, 650), # Obstáculo diagonal customizado do usuário
        (800, 700, 800, 600), (500, 550, 500, 650)
    ]
    pista_3_checkpoints = [
        (450, 100, 450, 250), (750, 100, 750, 250), (1100, 480, 950, 480),
        (950, 650, 1030, 600), (650, 700, 650, 550), (350, 700, 350, 550), (100, 400, 250, 400)
    ]

    return [
        {"paredes": pista_1_paredes, "checkpoints": pista_1_checkpoints, "largada": (350, 175), "angulo": 0},
        {"paredes": pista_2_paredes, "checkpoints": pista_2_checkpoints, "largada": (110, 680), "angulo": 90}, 
        {"paredes": pista_3_paredes, "checkpoints": pista_3_checkpoints, "largada": (200, 175), "angulo": 0}
    ]

# -------------------------------------------------------------
# 5. PERSISTÊNCIA DE DADOS (Exportação e Importação de Redes JSON)
# -------------------------------------------------------------
def salvar_melhor_carro(carro, pista_id):
    dados = {"pista_id": pista_id, "fitness": carro.fitness, "dna": carro.cerebro.obter_dna()}
    with open(f"melhor_carro_pista_{pista_id}.json", "w") as f:
        json.dump(dados, f)
    print(f"-> Melhor IA da Pista {pista_id} salva com sucesso!")

def carregar_melhor_carro(pista_id, p_x, p_y):
    nome_arquivo = f"melhor_carro_pista_{pista_id}.json"
    if os.path.exists(nome_arquivo):
        with open(nome_arquivo, "r") as f:
            dados = json.load(f)
        cerebro = RedeNeural.criar_do_dna(dados["dna"])
        print(f"-> Carregado cérebro pré-treinado da Pista {pista_id}")
        return Carro(p_x, p_y, cerebro)
    return None

# -------------------------------------------------------------
# 6. LOOP EXECUTÁVEL (Gerenciador do Pygame e Teclado Dinâmico)
# -------------------------------------------------------------
def executar():
    global populacao_tamanho, taxa_mutacao
    pistas_config = obter_dados_pistas()
    id_pista_atual = 0  
    
    def inicializar_pista(id_pista, cerebro_base=None):
        cfg = pistas_config[id_pista]
        px, py = cfg["largada"]
        ang = cfg["angulo"]
        novos_carros = []
        for _ in range(populacao_tamanho):
            c = Carro(px, py, cerebro_base)
            c.angulo = ang  
            novos_carros.append(c)
        return novos_carros

    populacao = inicializar_pista(id_pista_atual)
    geracao = 1
    executando = True
    
    while executando:
        cfg_atual = pistas_config[id_pista_atual]
        paredes_pista = cfg_atual["paredes"]
        checkpoints = cfg_atual["checkpoints"]
        
        # Monitoramento do teclado do usuário
        for evento in pygame.event.get():
            if evento.type == pygame.QUIT:
                executando = False
                
            if evento.type == pygame.KEYDOWN:
                if evento.key == pygame.K_s:
                    vivos = [c for c in populacao if c.vivo]
                    if vivos:
                        salvar_melhor_carro(max(vivos, key=lambda x: x.fitness), id_pista_atual + 1)
                        
                if evento.key == pygame.K_l:
                    cfg = pistas_config[id_pista_atual]
                    carregado = carregar_melhor_carro(id_pista_atual + 1, *cfg["largada"])
                    if carregado:
                        populacao = inicializar_pista(id_pista_atual, carregado.cerebro)
                        for c in populacao: c.angulo = cfg["angulo"]
                        geracao = 1
                        
                if evento.key in [pygame.K_1, pygame.K_2, pygame.K_3]:
                    if evento.key == pygame.K_1: id_pista_atual = 0
                    if evento.key == pygame.K_2: id_pista_atual = 1
                    if evento.key == pygame.K_3: id_pista_atual = 2
                    cfg_nova = pistas_config[id_pista_atual]
                    populacao = inicializar_pista(id_pista_atual)
                    for c in populacao: c.angulo = cfg_nova["angulo"]
                    geracao = 1
                
                if evento.key == pygame.K_r:
                    for carro in populacao:
                        carro.vivo = False
                    print("-> Pista resetada manualmente!")

                if evento.key == pygame.K_m:
                    populacao_tamanho = 80
                    taxa_mutacao = 0.25
                    print(f"-> MODO TURBO ATIVADO! Pop: {populacao_tamanho} | Mut: {taxa_mutacao*100}%")

                if evento.key == pygame.K_n:
                    populacao_tamanho = 50
                    taxa_mutacao = 0.05
                    print(f"-> MODO NORMAL ATIVADO! Pop: {populacao_tamanho} | Mut: {taxa_mutacao*100}%")

                if evento.key == pygame.K_u:
                    populacao_tamanho = 120
                    taxa_mutacao = 1.0
                    print("-> MODO ULTRA INSTÁVEL ATIVADO! MUTANTE TOTAL!")

        # Processamento físico e sequenciamento de checkpoints
        todos_mortos = True
        melhor_carro_atual = None
        maior_fitness = -99999
        
        for carro in populacao:
            if not carro.vivo: continue
            
            carro.atualizar(paredes_pista)
            
            idx_chk = carro.proximo_checkpoint % len(checkpoints)
            chk_atual = checkpoints[idx_chk]
            
            if carro.dist_ponto_segmento(carro.x, carro.y, *chk_atual) < 40:
                carro.proximo_checkpoint += 1
                carro.tempo_vida = 0 

            carro.fitness = (carro.proximo_checkpoint * 1000) + (carro.distancia_percorrida * 0.1)

            if carro.vivo:
                todos_mortos = False
                if carro.fitness > maior_fitness:
                    maior_fitness = carro.fitness
                    melhor_carro_atual = carro

        # Processamento de transição de gerações (Algoritmo Genético disparado)
        if todos_mortos:
            melhor_geracao = max(populacao, key=lambda x: x.fitness)
            
            if melhor_geracao.proximo_checkpoint >= 1: 
                salvar_melhor_carro(melhor_geracao, id_pista_atual + 1)
            else:
                print(f"-> Geração com rendimento baixo ({melhor_geracao.proximo_checkpoint} chk). Auto-salvamento pulado.")
                
            populacao = evoluir_populacao(populacao, *cfg_atual["largada"])
            for c in populacao: c.angulo = cfg_atual["angulo"]
            geracao += 1
            continue

        # Desenho dos elementos em tela
        tela.fill(COR_FUNDO)
        
        for parede in paredes_pista:
            pygame.draw.line(tela, COR_PAREDE, parede[:2], parede[2:], 4)
            
        for chk in checkpoints:
            pygame.draw.line(tela, (100, 100, 100), chk[:2], chk[2:], 1)
            
        for carro in populacao:
            carro.desenhar(tela, eh_melhor=(carro == melhor_carro_atual))
            
        # Atualização do HUD textual informativo
        texto_geracao = fonte.render(f"Geração: {geracao}", True, COR_TEXTO)
        texto_vivos = fonte.render(f"Vivos: {sum(1 for c in populacao if c.vivo)}/{len(populacao)}", True, COR_TEXTO)
        texto_pista = fonte.render(f"Pista Atual: {id_pista_atual + 1} (Teclas [1], [2] ou [3])", True, COR_TEXTO)
        texto_config = fonte.render(f"Mutação: {taxa_mutacao*100:.0f}% | Próxima Pop (Alvo): {populacao_tamanho}", True, (255, 255, 100))
        texto_controles = fonte.render("Comandos: [R] Reset | [N] Normal | [M] Turbo | [U] Ultra | [S] Salvar | [L] Carregar", True, COR_TEXTO)
        
        tela.blit(texto_geracao, (15, 15))
        tela.blit(texto_vivos, (15, 40))
        tela.blit(texto_pista, (15, 65))
        tela.blit(texto_config, (15, 90))
        tela.blit(texto_controles, (15, 115))

        pygame.display.flip()
        relogio.tick(FPS)

    pygame.quit()

if __name__ == "__main__":
    executar()