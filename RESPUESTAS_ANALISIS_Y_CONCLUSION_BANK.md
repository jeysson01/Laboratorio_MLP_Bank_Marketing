# RESPUESTAS A PREGUNTAS DE ANÁLISIS - LABORATORIO BANK MARKETING

## 1. ¿Qué diferencia existe entre un perceptrón simple y un perceptrón multicapa?

**Perceptrón Simple:**
- Tiene una sola capa de neuronas (capa de entrada y salida).
- Solo puede aprender patrones linealmente separables.
- Usa una función de activación simple (generalmente escalón o signo).
- No tiene capas ocultas, por lo que su capacidad de representación es limitada.
- No puede resolver problemas como XOR que requieren separación no lineal.

**Perceptrón Multicapa (MLP):**
- Tiene múltiples capas: entrada, una o más capas ocultas, y salida.
- Puede aprender patrones no lineales gracias a las capas ocultas.
- Usa funciones de activación no lineales (ReLU, sigmoid, tanh) en las capas ocultas.
- Utiliza el algoritmo de backpropagation para entrenar todas las capas.
- Puede aproximar cualquier función continua (teorema de aproximación universal).
- Es la base de las redes neuronales profundas modernas.

## 2. ¿Qué función cumplen las capas ocultas?

Las capas ocultas cumplen las siguientes funciones:

- **Transformación no lineal:** Permiten que la red aprenda relaciones no lineales entre las variables de entrada y la salida. Sin capas ocultas, la red sería equivalente a una regresión logística lineal.

- **Extracción de características:** Cada capa oculta puede aprender representaciones progresivamente más abstractas de los datos. Las primeras capas detectan patrones simples, mientras que las capas más profundas combinan estos patrones para detectar características más complejas.

- **Aumento de capacidad de representación:** Más capas y más neuronas aumentan la capacidad de la red para aprender funciones complejas, aunque también aumenta el riesgo de overfitting.

- **Jerarquía de representaciones:** En problemas complejos, las capas ocultas construyen una jerarquía donde cada capa transforma la representación de la capa anterior en una más útil para la tarea final.

En el caso de Bank Marketing, las capas ocultas permiten al modelo detectar combinaciones complejas de variables (edad + balance + estado civil + duración de llamada) que predicen si un cliente aceptará el depósito.

## 3. ¿Por qué fue necesario convertir variables categóricas a variables numéricas?

Fue necesario porque:

- **Las redes neuronales operan matemáticamente:** Los algoritmos de entrenamiento (backpropagation) requieren operaciones matemáticas (sumas, multiplicaciones, derivadas) que solo pueden realizarse sobre números.

- **Los pesos son numéricos:** Cada conexión neuronal tiene un peso numérico. No se puede multiplicar un peso por una categoría como "management" o "married".

- **One-Hot Encoding:** La técnica usada (One-Hot Encoding) convierte cada categoría en un vector binario. Por ejemplo, la variable "job" con valores ["management", "technician", "blue-collar"] se convierte en tres columnas binarias: [1,0,0], [0,1,0], [0,0,1].

- **Preservación de información:** Esta conversión permite que la red capture la información categórica sin perder detalles, a costa de aumentar la dimensionalidad del problema.

- **Compatibilidad con scikit-learn:** La librería scikit-learn requiere que todas las características sean numéricas para sus estimadores, incluyendo MLPClassifier.

## 4. ¿Por qué se estandarizan las variables numéricas antes de entrenar una red neuronal?

La estandarización (StandardScaler) es crucial porque:

- **Convergencia más rápida:** Las redes neuronales usan optimización por gradiente descendente. Si las variables tienen escalas muy diferentes (ej. edad: 20-80, balance: 0-100000), el gradiente será dominado por la variable de mayor escala, haciendo que el entrenamiento sea lento o inestable.

- **Evitar saturación de neuronas:** Si los valores son muy grandes, las funciones de activación (como sigmoid o tanh) pueden saturarse (output cercano a 0 o 1), haciendo que los gradientes sean casi cero y el aprendizaje se detenga.

- **Equilibrio en el aprendizaje:** Estandarizar (media=0, desviación estándar=1) asegura que todas las variables contribuyan de manera equitativa al aprendizaje.

- **Mejor rendimiento numérico:** Los algoritmos de optimización funcionan mejor cuando las variables están en rangos similares.

- **Consistencia con regularización:** Técnicas como L2 regularización asumen que las características están en escalas similares para penalizar equitativamente.

En Bank Marketing, variables como "balance" (miles de dólares) y "campaign" (número de llamadas, 1-50) tienen escalas muy diferentes, por lo que la estandarización es esencial.

## 5. ¿Qué significa `hidden_layer_sizes=(16, 8)`?

`hidden_layer_sizes=(16, 8)` define la arquitectura de las capas ocultas del MLP:

- **(16, 8)** es una tupla que indica el número de neuronas en cada capa oculta.
- **Primera capa oculta:** 16 neuronas
- **Segunda capa oculta:** 8 neuronas
- **Total de capas ocultas:** 2

**Arquitectura completa:**
- Capa de entrada: número de características después de One-Hot Encoding (muchas columnas)
- Capa oculta 1: 16 neuronas (con activación ReLU)
- Capa oculta 2: 8 neuronas (con activación ReLU)
- Capa de salida: 1 neurona (para clasificación binaria)

**Interpretación:**
- La primera capa oculta (16) puede aprender 16 patrones o combinaciones diferentes de las características de entrada.
- La segunda capa oculta (8) combina esas 16 representaciones en 8 representaciones más abstractas.
- La reducción de 16 a 8 neuronas es una forma de compresión que puede ayudar a generalizar mejor.

Esta arquitectura es relativamente pequeña, lo que es apropiado para evitar overfitting en un dataset de tamaño moderado como Bank Marketing.

## 6. ¿Qué métrica considera más importante para este caso: accuracy, precision, recall o F1-score? Justifique.

Para este caso de Bank Marketing, considero que **Recall** es la métrica más importante, con las siguientes justificaciones:

**Contexto del negocio:**
- El banco quiere identificar clientes que aceptarán el depósito (clase "yes").
- La clase "yes" es minoritaria (11.7% vs 88.3% "no"), lo que indica un dataset desbalanceado.
- El costo de no contactar a un cliente que diría "yes" (falso negativo) es una oportunidad perdida de venta.
- El costo de contactar a un cliente que dirá "no" (falso positivo) es tiempo del personal telefónico, pero no es tan costoso como perder una venta.

**Por qué Recall:**
- **Recall** mide la proporción de clientes que realmente dirían "yes" que el modelo identifica correctamente.
- Un Recall alto significa que el modelo captura la mayoría de las oportunidades de venta.
- En marketing, es mejor tener algunos falsos positivos (llamar a clientes que dirán no) que perder verdaderos positivos (no llamar a clientes que dirían sí).

**Por qué NO las otras métricas:**
- **Accuracy (90.05%) es engañosa** porque el dataset está desbalanceado. Un modelo que siempre predice "no" tendría 88.3% accuracy sin ser útil.
- **Precision (61.84%) es importante pero secundaria** porque mide la calidad de las predicciones positivas. Es útil para no desperdiciar recursos, pero perder oportunidades es peor.
- **F1-score (47.84%) es un balance** entre precision y recall, pero en este contexto priorizaría recall.

**Recomendación práctica:**
El banco debería optimizar para Recall mientras mantiene un Precision aceptable. Incluso podría ajustar el umbral de decisión para aumentar Recall a costa de algo de Precision, dependiendo del costo relativo de las llamadas telefónicas vs el valor de los depósitos.

## 7. ¿Qué riesgos existen si el banco usa este modelo para tomar decisiones comerciales reales?

**Riesgos técnicos:**
- **Overfitting:** El modelo puede haber memorizado patrones específicos del dataset que no generalizan a nuevos clientes o cambios en las condiciones del mercado.
- **Data drift:** Los patrones de comportamiento de los clientes pueden cambiar con el tiempo (crisis económicas, cambios en la competencia, nuevas regulaciones), haciendo que el modelo se vuelva obsoleto.
- **Desbalance de clases:** El modelo tiene bajo Recall (39%), lo que significa que pierde el 61% de las oportunidades reales de venta.

**Riesgos éticos y de sesgo:**
- **Sesgo demográfico:** Si el dataset histórico contiene sesgos (ej. discriminación por edad, ocupación, ubicación), el modelo puede perpetuar o amplificar estos sesgos.
- **Discriminación injusta:** El modelo podría sistemáticamente excluir ciertos grupos demográficos de las ofertas, lo que podría tener implicaciones legales y éticas.
- **Falta de transparencia:** Las redes neuronales son "cajas negras"; es difícil explicar por qué el modelo rechaza a un cliente específico, lo que es problemático para regulaciones como GDPR.

**Riesgos de negocio:**
- **Pérdida de clientes:** Si el modelo excluye sistemáticamente a clientes valiosos, estos podrían sentirse discriminados y cambiar de banco.
- **Dependencia excesiva:** El personal podría confiar ciegamente en el modelo sin aplicar juicio humano, perdiendo oportunidades que el modelo no captura.
- **Costos de implementación:** Mantener y monitorear el modelo en producción requiere recursos significativos.

**Recomendaciones de mitigación:**
- Monitorear continuamente el rendimiento del modelo en producción
- Realizar auditorías de sesgo regularmente
- Mantener supervisión humana en decisiones críticas
- Actualizar el modelo periódicamente con datos frescos
- Implementar sistemas de explicabilidad (SHAP, LIME)
- Tener un plan de contingencia si el modelo falla

## 8. ¿Por qué un modelo más grande no siempre es mejor?

Un modelo más grande (más capas, más neuronas) no siempre es mejor por varias razones:

**Overfitting (Sobreajuste):**
- Modelos más grandes tienen más parámetros y mayor capacidad para memorizar el ruido en los datos de entrenamiento.
- Pueden aprender patrones específicos del dataset de entrenamiento que no generalizan a datos nuevos.
- En Bank Marketing, la arquitectura (32, 16, 8) tiene mejor F1-score (53.99%) que (16, 8) (47.84%), pero la diferencia no es dramática, sugiriendo que el modelo más grande podría estar empezando a sobreajustar.

**Complejidad computacional:**
- Más neuronas y capas requieren más tiempo de entrenamiento y más recursos computacionales.
- En producción, modelos más grandes son más lentos para hacer predicciones, lo que puede ser un problema si se necesitan predicciones en tiempo real.

**Dimensión de Vapnik-Chervonenkis (VC):**
- La capacidad de generalización de un modelo está relacionada con la relación entre el número de parámetros y el número de ejemplos de entrenamiento.
- Si el modelo es demasiado grande para el tamaño del dataset, la generalización empeora.

**Problema de vanishing gradient:**
- En redes muy profundas, los gradientes pueden volverse muy pequeños durante el backpropagation, haciendo que las primeras capas no aprendan efectivamente.

**Interpretabilidad:**
- Modelos más grandes son más difíciles de interpretar y explicar, lo que es importante en contextos regulados como la banca.

**Resultado empírico en este laboratorio:**
| Arquitectura | Accuracy | Precision | Recall | F1-score |
|--------------|----------|-----------|--------|----------|
| (8,) | 90.28% | 64.66% | 37.24% | 47.26% |
| (16, 8) | 90.05% | 61.84% | 39.00% | 47.84% |
| (32, 16, 8) | 90.53% | 62.52% | 47.51% | 53.99% |

La arquitectura más grande (32, 16, 8) tiene mejor F1-score, pero la arquitectura más simple (8,) tiene mejor Precision. Esto muestra que no hay una arquitectura claramente superior y que la elección depende del objetivo específico del negocio.

**Principio de parsimonia:**
En machine learning, generalmente se prefieren modelos más simples si logran un rendimiento comparable, porque son más robustos, más fáciles de mantener y menos propensos a overfitting.

---

# CONCLUSIÓN FINAL (Máximo 10 líneas)

Este laboratorio implementó exitosamente un Perceptrón Multicapa para predecir aceptación de depósitos bancarios usando el dataset UCI Bank Marketing. El modelo alcanzó 90.05% accuracy, pero el bajo Recall (39%) revela limitaciones importantes debido al desbalance de clases (88.3% "no" vs 11.7% "yes"). La comparación de arquitecturas mostró que el modelo más complejo (32, 16, 8) obtuvo el mejor F1-score (53.99%), pero la arquitectura más simple (8,) tuvo mejor Precision (64.66%). Para producción, recomendaría la arquitectura (32, 16, 8) por su mejor balance de métricas, pero con técnicas adicionales como SMOTE para manejar el desbalance de clases. El laboratorio demostró que las redes neuronales pueden resolver problemas de negocio reales, pero requieren evaluación rigurosa, monitoreo continuo y consideraciones éticas antes de implementación en producción.
