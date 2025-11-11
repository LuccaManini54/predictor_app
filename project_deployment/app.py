from flask import Flask, render_template, request, jsonify
import pandas as pd
import pickle
import io
import base64
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

app = Flask(__name__)

# Carregar modelo e scaler
with open('modelo_randomforest.pkl', 'rb') as f:
    modelo = pickle.load(f)
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Carregar faixas
with open('faixas.json', 'r', encoding='utf-8') as f:
    faixas = json.load(f)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/faixas')
def get_faixas():
    return jsonify(faixas)

@app.route('/prever', methods=['POST'])
def prever():
    try:
        data = request.json
        
        # Coletar dados de entrada
        dados = {
            'id_regiao': int(data['id_regiao']),
            'dolar': float(data['dolar']),
            'faixa_faturamento_anual': int(data['faixa_faturamento_anual']),
            'faixa_idade_empresa': int(data['faixa_idade_empresa']),
            'faixa_n_lojas': int(data['faixa_n_lojas']),
            'faixa_n_funcionarios': int(data['faixa_n_funcionarios']),
            'faixa_capital_social': int(data['faixa_capital_social']),
            'faixa_total_produtos': int(data['faixa_total_produtos'])
        }
        
        # Dados do produto
        preco_lista_unitario = float(data['preco_lista'])
        custos_unitario = float(data['custos_impostos'])
        quantidade = int(data['quantidade'])
        contraproposta_total = float(data['contraproposta'])
        
        # Fazer predição
        colunas = [
            'id_regiao',
            'dolar',
            'faixa_faturamento_anual',
            'faixa_idade_empresa',
            'faixa_n_lojas',
            'faixa_n_funcionarios',
            'faixa_capital_social',
            'faixa_total_produtos'
        ]
        
        df = pd.DataFrame([dados], columns=colunas)
        dados_scaled = scaler.transform(df)
        classe = int(modelo.predict(dados_scaled)[0])
        probabilidades = modelo.predict_proba(dados_scaled)[0].tolist()
        
        # Mapear classe para faixa e desconto médio
        faixas_desconto = {
            1: ('0% - 8%', 0.04),    # média de 4%
            2: ('8% - 16%', 0.12),   # média de 12%
            3: ('16% - 24%', 0.20)   # média de 20%
        }
        
        faixa_recomendada, desconto_medio = faixas_desconto[classe]
        
        # Calcular proposta inicial do vendedor
        # Proposta = (Preço de Lista * Quantidade) * (1 - desconto_medio)
        preco_lista_total = preco_lista_unitario * quantidade
        proposta_inicial_total = preco_lista_total * (1 - desconto_medio)
        
        # Calcular margens: (preço - custos) / preço
        # Todas baseadas no valor TOTAL do pacote
        custos_total = custos_unitario * quantidade
        
        margem_lista = ((preco_lista_total - custos_total) / preco_lista_total) * 100 if preco_lista_total > 0 else 0
        margem_inicial = ((proposta_inicial_total - custos_total) / proposta_inicial_total) * 100 if proposta_inicial_total > 0 else 0
        margem_contraproposta = ((contraproposta_total - custos_total) / contraproposta_total) * 100 if contraproposta_total > 0 else 0
        
        # Criar gráfico
        plt.figure(figsize=(10, 6))
        categorias = ['Preço de Lista\n(Sem Desconto)', 'Proposta Limite\n(Vendedor)', 'Contraproposta\n(Cliente)']
        margens = [margem_lista, margem_inicial, margem_contraproposta]
        valores = [preco_lista_total, proposta_inicial_total, contraproposta_total]
        cores = ['#3498db', '#f39c12', '#e74c3c']
        
        # Criar barras (suporta valores negativos)
        barras = plt.bar(categorias, margens, color=cores, alpha=0.85, 
                        edgecolor='#2c3e50', linewidth=2.5, width=0.6)
        
        # Calcular limites do eixo Y para acomodar valores negativos
        margem_min = min(margens)
        margem_max = max(margens)
        
        # Ajustar limites do gráfico
        if margem_min < 0:
            y_min = margem_min * 1.2
        else:
            y_min = 0
            
        y_max = margem_max * 1.25 if margem_max > 0 else 10
        
        # Adicionar valores nas barras
        for i, (barra, margem, valor) in enumerate(zip(barras, margens, valores)):
            altura = barra.get_height()
            
            # Posição do texto (acima se positivo, abaixo se negativo)
            if altura >= 0:
                y_pos = altura + abs(y_max - y_min) * 0.02
                va_align = 'bottom'
            else:
                y_pos = altura - abs(y_max - y_min) * 0.02
                va_align = 'top'
            
            # Margem percentual
            plt.text(barra.get_x() + barra.get_width()/2., y_pos,
                    f'{margem:.1f}%',
                    ha='center', va=va_align, fontsize=16, fontweight='bold',
                    color=cores[i])
            
            # Valor total em reais (sempre dentro da barra ou próximo)
            if abs(altura) > 5:  # Só coloca dentro se a barra for grande o suficiente
                y_text_pos = altura / 2
                plt.text(barra.get_x() + barra.get_width()/2., y_text_pos,
                        f'R$ {valor:.2f}',
                        ha='center', va='center', fontsize=12, fontweight='bold',
                        color='white', bbox=dict(boxstyle='round,pad=0.6', 
                                                facecolor='black', alpha=0.8))
            else:
                # Se a barra for muito pequena, coloca ao lado
                if altura >= 0:
                    y_text_pos = altura + abs(y_max - y_min) * 0.08
                else:
                    y_text_pos = altura - abs(y_max - y_min) * 0.08
                plt.text(barra.get_x() + barra.get_width()/2., y_text_pos,
                        f'R$ {valor:.2f}',
                        ha='center', va='center', fontsize=11, fontweight='bold',
                        color='#2c3e50',
                        bbox=dict(boxstyle='round,pad=0.4', facecolor='white', 
                                 edgecolor=cores[i], linewidth=2))
        
        plt.ylabel('Margem de Lucro (%)', fontsize=14, fontweight='bold', color='#2c3e50')
        plt.title(f'Comparação de Margens - Pacote com {quantidade} unidades\n(Preço - Custos) / Preço', 
                 fontsize=16, fontweight='bold', pad=20, color='#2c3e50')
        
        plt.ylim(y_min, y_max)
        plt.grid(axis='y', alpha=0.3, linestyle='--', linewidth=1)
        
        # Linha de zero mais destacada
        plt.axhline(y=0, color='#34495e', linewidth=2.5, linestyle='-', zorder=3)
        
        ax = plt.gca()
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#34495e')
        ax.spines['bottom'].set_color('#34495e')
        
        # Adicionar área de prejuízo se houver valores negativos
        if margem_min < 0:
            ax.axhspan(y_min, 0, alpha=0.1, color='red', zorder=0)
            ax.text(0.02, -0.02, 'Área de Prejuízo', transform=ax.transAxes,
                   fontsize=9, color='#e74c3c', style='italic', alpha=0.7)
        
        plt.tight_layout()
        
        # Converter gráfico para base64
        img = io.BytesIO()
        plt.savefig(img, format='png', dpi=100, bbox_inches='tight')
        img.seek(0)
        grafico_base64 = base64.b64encode(img.getvalue()).decode()
        plt.close()
        
        return jsonify({
            'success': True,
            'classe': classe,
            'faixa_recomendada': faixa_recomendada,
            'probabilidades': probabilidades,
            'desconto_medio': desconto_medio * 100,
            'valor_inicial': proposta_inicial_total,
            'quantidade': quantidade,
            'margem_lista': round(margem_lista, 2),
            'margem_inicial': round(margem_inicial, 2),
            'margem_contraproposta': round(margem_contraproposta, 2),
            'grafico': grafico_base64
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

# O Gunicorn será usado para rodar a aplicação em produção.
