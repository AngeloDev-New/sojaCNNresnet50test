// Elementos do DOM
const inpNet = document.getElementById('inpNet');
const inpMask = document.getElementById('inpMask');
const form = document.querySelector('.form');
const imp = document.querySelector('#imageIn');
const dropping = document.querySelector('#dropping');
const n_networkbtn = document.querySelector('.plusModel');
const n_networkbtn_close = document.querySelector('.closebtn');

// Gerenciamento de arquivo de rede
inpNet.addEventListener('change', e => {
    const file = e.target.files[0];
    if (file) {
        inpMask.innerText = file.name;
    }
});

inpMask.addEventListener('click', () => {
    inpNet.click();
});

// Submissão do formulário
form.addEventListener('submit', event => {
    event.preventDefault();
    startLoading();
    
    const dados = new FormData(form);
    const select = document.getElementById('arquiteturas');
    const selectText = select.options[select.selectedIndex].text;
    dados.set('ark', selectText);
    
    fetch('/newNetwork', {
        method: "POST",
        body: dados
    })
    .then(resp => resp.json())
    .then(data => {
        addNetwork(data);
        endLoading();
        form.reset();
        inpMask.innerText = 'Escolher Rede';
    })
    .catch(err => {
        endLoading();
        alert('Erro ao adicionar rede: ' + err);
    });
});

// Upload de imagem
dropping.addEventListener('click', () => {
    imp.click();
});

imp.addEventListener('change', event => {
    const file = event.target.files[0];
    if (!file) return;
    
    const img_test = document.getElementById('testImage');
    const droptext = document.querySelector('.droptext');
    
    img_test.src = URL.createObjectURL(file);
    img_test.style.display = 'block';
    droptext.style.display = 'none';
    
    startLoading();
    
    const formData = new FormData();
    formData.append("file", file);
    
    fetch('/prevImage', {
        method: "POST",
        body: formData
    })
    .then(res => res.json())
    .then(data => {
        endLoading();
        createGraph(data);
    })
    .catch(err => {
        endLoading();
        alert('Erro ao processar imagem: ' + err);
    });
});

// Menu de redes
n_networkbtn.addEventListener('click', () => {
    document.querySelector('.menuAddNetwork').style.display = 'flex';
});

n_networkbtn_close.addEventListener('click', () => {
    document.querySelector('.menuAddNetwork').style.display = 'none';
});

// Funções de loading
const startLoading = () => {
    document.querySelector('.loding').style.display = 'flex';
};

const endLoading = () => {
    document.querySelector('.loding').style.display = 'none';
};

// Adicionar rede à lista
const addNetwork = (model_unit) => {
    const model = document.createElement('div');
    model.classList.add('model');
    
    const delIcon = document.createElement('div');
    delIcon.classList.add('delIcon');
    delIcon.innerHTML = `<p>Deletar</p>`;
    
    delIcon.addEventListener('click', () => {
        startLoading();
        fetch('/models', {
            method: 'DELETE',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ id: model_unit.id })
        })
        .then(resp => resp.json())
        .then(data => {
            endLoading();
            if ('erro' in data) {
                alert('Erro ao deletar: ' + data.erro);
            } else {
                model.remove();
            }
        })
        .catch(err => {
            endLoading();
            alert('Falha ao deletar item');
        });
    });
    
    const h1 = document.createElement('h1');
    const h2 = document.createElement('h2');
    const h3 = document.createElement('h3');
    
    h1.innerText = `Model Name: ${model_unit['name']}`;
    h2.innerText = `Model Ark: ${model_unit['ark']}`;
    h3.innerText = `id:#${model_unit['id']}`;
    
    model.appendChild(delIcon);
    model.appendChild(h1);
    model.appendChild(h2);
    model.appendChild(h3);
    
    const parent = document.querySelector('.networks');
    parent.appendChild(model);
};

// Criar gráficos de previsão
const createGraph = predicts => {
    const container = document.getElementById('local_predicts');
    container.innerHTML = '';
    
    if (!predicts || predicts.length === 0) {
        container.innerHTML = '<p style="color: white; text-align: center;">Nenhuma previsão disponível</p>';
        return;
    }
    
    predicts.forEach(predict => {
        const networkDiv = document.createElement('div');
        networkDiv.classList.add('local_predict');
        
        const title = document.createElement('h2');
        title.innerText = `Rede ${predict['name']}`;
        networkDiv.appendChild(title);
        
        const list = document.createElement('ul');
        const graph = document.createElement('div');
        graph.classList.add('graph');
        
        // Encontrar a probabilidade máxima para normalização visual
        const maxProb = Math.max(...predict['prev']);
        
        predict['prev'].forEach((prob, i) => {
            // Lista de probabilidades
            const li = document.createElement('li');
            const percentage = (prob * 100).toFixed(2);
            li.innerText = `${CLASSES[i] || 'Classe ' + i}: ${percentage}%`;
            list.appendChild(li);
            
            // Barra do gráfico
            const barra = document.createElement('div');
            barra.classList.add('barra');
            
            // Calcula altura proporcional (mínimo 10px para visualização)
            const heightPercent = Math.max((prob / maxProb) * 100, 5);
            barra.style.height = `${heightPercent}%`;
            
            // Label da classe
            const rotulo = document.createElement('h1');
            rotulo.innerText = CLASSES[i] || `C${i}`;
            barra.appendChild(rotulo);
            
            // Percentual na barra
            const percentLabel = document.createElement('div');
            percentLabel.classList.add('percent');
            percentLabel.innerText = `${percentage}%`;
            barra.appendChild(percentLabel);
            
            graph.appendChild(barra);
        });
        
        networkDiv.appendChild(list);
        networkDiv.appendChild(graph);
        container.appendChild(networkDiv);
    });
};

// Constantes
const CLASSES = ['VE', 'VC', 'V1', 'V2', 'V3', 'V4'];

// Inicialização
const init_loading = () => {
    // Carregar arquiteturas
    fetch('/arks')
        .then(resp => resp.json())
        .then(arks => {
            arks.forEach(ark => {
                const opt = document.createElement('option');
                opt.value = ark['extention'];
                opt.innerText = ark['name'];
                document.getElementById('arquiteturas').appendChild(opt);
            });
        })
        .catch(err => console.error('Erro ao carregar arquiteturas:', err));
    
    // Atualizar accept do input quando arquitetura mudar
    document.getElementById('arquiteturas').addEventListener('change', e => {
        const extention = e.target.value;
        inpNet.accept = extention;
    });
    
    // Carregar modelos existentes
    fetch('/models')
        .then(resp => resp.json())
        .then(models => {
            models.forEach(model => addNetwork(model));
        })
        .catch(err => console.error('Erro ao carregar modelos:', err));
};

// Iniciar aplicação
init_loading();