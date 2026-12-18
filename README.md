# Agente de razonamiento cíclico con LangGraph

Pre-entrega 5 del curso AI Coder. Las entregas anteriores están en [ai-coder-house](https://github.com/madezdev/ai-coder-house) y [ai-coder-house-rag-pinecone](https://github.com/madezdev/ai-coder-house-rag-pinecone).

Un agente ReAct que responde preguntas sobre los clientes y los pedidos de una tienda simulada. El grafo es un ciclo: el modelo decide qué herramienta llamar, la herramienta responde, y el resultado vuelve al modelo hasta que tiene con qué contestar. La conversación de cada `thread_id` se guarda en SQLite, así que una pregunta de seguimiento ("¿y el último?") se entiende aunque el proceso se haya reiniciado. Todo corre de forma asíncrona.

## Instalación

Se requiere Python 3.12 y una clave de OpenAI.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Completa la clave en `.env`. El archivo está excluido de Git, y las variables se leen únicamente de ahí, no de las del sistema.

| Variable | Descripción |
| --- | --- |
| `OPENAI_API_KEY` | Obligatoria |
| `LLM_MODEL` | Modelo de chat; por defecto `gpt-4o-mini` |
| `LLM_REASONING_EFFORT` | Solo para modelos de razonamiento: `none`, `low`, `medium`, `high`, `xhigh` o `max`. Vacía, el modelo corre con `temperature=0` |
| `CHECKPOINT_DB` | Archivo SQLite de la memoria; por defecto `checkpoints.sqlite`, en la raíz del proyecto |

OpenAI anunció que da de baja `gpt-4o-mini` el 14 de enero de 2027 y recomienda reemplazarlo por `gpt-6-luna`. Ese modelo admite herramientas en Chat Completions solo con el razonamiento apagado, así que el cambio son dos líneas del `.env`: `LLM_MODEL=gpt-6-luna` y `LLM_REASONING_EFFORT=none`.

## Uso

```bash
python -m order_agent.demo                 # hilo nuevo: demo-AAAAMMDD-HHMMSS
python -m order_agent.demo --hilo demo-102 # o un thread_id elegido
python -m unittest discover -s tests -t .  # pruebas, sin llamar a la API
```

La demo hace dos preguntas en el mismo hilo: "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?" y después "¿y el último?". Muestra cada paso en la consola y guarda la traza en `trazas/<hilo>.json` y `trazas/<hilo>.log`. Si se repite un `--hilo`, el agente sigue la conversación que ya tenía ese hilo, y la traza de ese hilo se reescribe con los turnos nuevos. La traza se escribe después de cada turno: si el segundo falla, queda la del primero.

## Qué pide la consigna y dónde está

| Consigna | Dónde |
| --- | --- |
| Estado del agente que hereda de `MessagesState` | `AgentState` en `order_agent/graph.py` |
| Nodo del modelo con `llm.bind_tools()` | `build_graph` en `order_agent/graph.py` |
| `ToolNode` y arista condicional con `tools_condition` | `build_graph` y `route_after_model` en `order_agent/graph.py` |
| Grafo cíclico: de las herramientas se vuelve al modelo | `builder.add_edge(TOOLS_NODE, MODEL_NODE)` en `order_agent/graph.py` |
| Dos herramientas `@tool` con docstrings detallados | `buscar_cliente` y `buscar_pedidos` en `order_agent/tools.py` |
| Base de pedidos simulada | `order_agent/data.py` |
| Una pregunta que obliga a 2 llamadas o más | [Por qué hacen falta dos llamadas](#por-qué-hacen-falta-dos-llamadas) |
| Errores que el agente usa para reintentar o pedir una aclaración | [Errores](#errores), `order_agent/tools.py` |
| Memoria persistente por `thread_id` con `AsyncSqliteSaver` | `order_agent/demo.py`, [Memoria](#memoria) |
| Todo asíncrono: `ainvoke`, `astream` | `run_turn` en `order_agent/runner.py` (`astream`); las pruebas usan también `ainvoke` |
| `recursion_limit=10` en cada invocación | `RECURSION_LIMIT` en `order_agent/graph.py`, `config_for` en `order_agent/runner.py` |
| Recorte de mensajes con `trim_messages` | `context_window` en `order_agent/graph.py` |
| Script de demo con la pregunta y el seguimiento en el mismo hilo | `order_agent/demo.py` |
| Traza ReAct en `trazas/` como `.json` y `.log` | `order_agent/trace.py`, `trazas/` |
| Pruebas sin red | `tests/`, [Pruebas](#pruebas) |

## Estructura

```text
order_agent/
├── settings.py   # Lectura del .env y modelo de chat
├── data.py       # Base simulada: cinco clientes y sus pedidos
├── tools.py      # Herramientas buscar_cliente y buscar_pedidos
├── graph.py      # Estado, grafo ReAct, recorte de contexto y recursion_limit
├── runner.py     # Un turno con astream: registra cada paso del ciclo
├── trace.py      # Traza en JSON y en texto
└── demo.py       # Script de demo
tests/            # Pruebas con un modelo falso
trazas/           # Trazas de la demo
```

## Cómo funciona

```mermaid
flowchart LR
    S((START)) --> M[modelo]
    M -- "pide herramientas" --> T[tools]
    T --> M
    M -- "argumentos que no son JSON" --> M
    M -- "responde" --> E((END))
```

- **Estado**: `AgentState` hereda de `MessagesState`. Su única clave, `messages`, usa el reducer `add_messages`: cada nodo devuelve solo sus mensajes nuevos y el reducer los agrega al historial del hilo.
- **Nodo `modelo`**: arma el prompt con las instrucciones del sistema y la ventana de mensajes recortada, y llama al modelo con las herramientas enlazadas por `bind_tools`. Las instrucciones le piden que, antes de cada llamada, escriba en una línea qué va a buscar: ese texto es el razonamiento que muestra la traza.
- **Arista condicional**: `tools_condition` mira el último mensaje. Si el modelo pidió herramientas va a `tools`, y si no termina. `route_after_model` lo envuelve para un solo caso más: si el modelo escribió una llamada con argumentos que no son JSON, el nodo `modelo` ya la respondió con un error y el grafo vuelve al modelo (ver [Errores](#errores)).
- **Nodo `tools`**: un `ToolNode` ejecuta las llamadas pedidas y devuelve un `ToolMessage` por cada una. De ahí el grafo vuelve siempre al modelo, que lee el resultado y decide si necesita otra herramienta o si ya puede responder.

### Herramientas

| Herramienta | Recibe | Devuelve |
| --- | --- | --- |
| `buscar_cliente` | `cliente_id` (entero) o `nombre` (sin distinguir mayúsculas ni tildes) | Ficha del cliente en JSON: id, nombre, ciudad y cuenta (`CTA-XXXX`) |
| `buscar_pedidos` | `cuenta` (`CTA-XXXX`) | Cantidad de pedidos, total en ARS y la lista ordenada del más antiguo al más reciente |

Los docstrings son lo que el modelo lee para elegir una herramienta. Por eso dicen en qué orden se usan, el formato de cada argumento, qué devuelve cada una y qué hacer ante cada error.

### Por qué hacen falta dos llamadas

En la base simulada, los pedidos están archivados por la cuenta del cliente (`CTA-8K2M`), no por su número (102), como pasa cuando el número de cliente y la cuenta de facturación son datos distintos. Para responder "¿cuántos pedidos tuvo el cliente 102?", el agente primero busca al cliente para conocer su cuenta, y con la cuenta busca los pedidos. `buscar_pedidos` devuelve también la cantidad y el total, así el modelo no tiene que sumar.

### Errores

Una búsqueda que falla no corta el grafo: la herramienta lanza una `ToolException` y, como tiene `handle_tool_error` activado, el mensaje vuelve al modelo como la observación de ese paso. Cada mensaje empieza con `Error:` y dice qué hacer.

| Caso | Mensaje | Qué hace el agente |
| --- | --- | --- |
| Cliente inexistente (`cliente_id=999`) | `Error: no existe el cliente 999...` | Pide al usuario que confirme el número |
| Dato incompleto: ni número ni nombre | `Error: dato incompleto, falta cliente_id o nombre...` | Pide el dato que falta |
| Nombre ambiguo (`"Bruno"`) | Lista los candidatos: 102 Bruno Díaz y 104 Bruno Fernández | Pide que el usuario elija |
| Número en lugar de cuenta (`buscar_pedidos("102")`) | `Error: '102' no es una cuenta...` y sugiere `buscar_cliente` | Busca la cuenta y reintenta |
| Cuenta inexistente | `Error: la cuenta CTA-ZZZZ no existe...` | Vuelve a buscar al cliente |

Una cuenta sin pedidos no es un error: devuelve cantidad 0. Los errores repiten el argumento recibido hasta 40 caracteres, para que uno enorme no llene el contexto.

Dos fallas del modelo se resuelven antes de llegar a las herramientas:

- **Argumentos que no son JSON**: ChatOpenAI deja esas llamadas en `invalid_tool_calls`, que `tools_condition` no ve. Sin más, el turno terminaría sin respuesta y la llamada quedaría en el hilo sin resultado. El nodo `modelo` responde cada llamada de ese mensaje con un `ToolMessage` de error y el grafo vuelve al modelo, que la repite con argumentos válidos.
- **Un número de cliente de más de 64 bits**: es JSON válido, pero el checkpointer guarda los mensajes con msgpack, que no admite enteros de ese tamaño. `storable_reply` lo pasa como texto, Pydantic lo vuelve a convertir y la herramienta responde que el cliente no existe.

### Memoria

Cada invocación lleva `{"configurable": {"thread_id": ...}}`. `AsyncSqliteSaver` guarda el estado del grafo después de cada paso, y al recibir una pregunta nueva en el mismo hilo recupera los mensajes anteriores. Así el modelo sabe que "¿y el último?" habla del cliente 102. Otro `thread_id` empieza sin historial.

La demo abre y cierra la conexión a SQLite en cada turno. El seguimiento solo se entiende si la memoria se leyó del archivo, no de la memoria del proceso. Al final, la traza registra cuántos mensajes quedaron guardados en el hilo.

### Límite de recursión

Cada invocación lleva `recursion_limit=10`, en la raíz del config. Un paso es la ejecución de un nodo, y una consulta con dos búsquedas usa cinco: modelo, tools, modelo, tools y modelo. Diez pasos dejan lugar para reintentar después de un error, y cortan a un modelo que no deja de pedir herramientas. LangGraph corta con `GraphRecursionError`: `run_turn` lo captura, marca el turno como cortado y responde que no pudo resolver la consulta en 10 pasos.

Si el corte cae justo después de que el modelo pidió una herramienta, el checkpoint queda con una llamada sin resultado, y la API de OpenAI rechaza ese historial. Antes de cada llamada al modelo, `drop_unanswered_tool_calls` deja afuera esas llamadas, así el hilo sigue funcionando.

### Recorte de mensajes

`context_window` pasa el historial por `trim_messages` antes de cada llamada al modelo. Conserva los últimos mensajes que entran en 3000 tokens (contados con `count_tokens_approximately`), y la ventana empieza siempre en una pregunta del usuario, para que ninguna llamada a una herramienta quede separada de su resultado. Si el turno actual solo ya supera el límite, va completo: sin él, el modelo no puede responder.

## Pruebas

```bash
python -m unittest discover -s tests -t .
```

Ninguna prueba llama a la API: `tests/fakes.py` tiene un modelo de chat que responde según un guion y registra cada prompt que recibe.

| Archivo | Qué cubre |
| --- | --- |
| `test_tools.py` | Búsquedas por número y por nombre, pedidos ordenados con cantidad y total, y cada error devuelto como `ToolMessage` con estado `error` |
| `test_graph.py` | El ciclo con dos llamadas antes de responder, el reintento después de un error, la aclaración ante un cliente inexistente, la memoria por `thread_id` (también reabriendo SQLite), el corte por `recursion_limit` y el recorte de mensajes |
| `test_demo.py` | Lectura del `.env`, el formato de la traza y la demo completa, con el modelo falso y una base SQLite temporal |
| `test_edge_cases.py` | Casos borde: nombres con espacios dobles o solo tildes, cuentas con caracteres parecidos, argumentos de tipo incorrecto o que no son JSON, números de más de 64 bits, dos turnos a la vez en un hilo, la ventana de contexto con cualquier presupuesto y una falla del modelo en el segundo turno de la demo |

## Limitaciones conocidas

- La base es simulada y vive en memoria: cinco clientes y siete pedidos.
- `trim_messages` limita lo que recibe el modelo, no lo que se guarda: el checkpoint conserva el hilo completo y crece con cada turno.
- `count_tokens_approximately` estima unos cuatro caracteres por token. Para el límite de la ventana alcanza, pero no es el conteo exacto del modelo.
- Dos turnos a la vez en un mismo hilo se ejecutan uno después del otro (`run_turn` toma un lock por `thread_id`), pero solo dentro de un proceso. Varios procesos escribiendo el mismo hilo a la vez necesitarían un checkpointer como el de Postgres.
