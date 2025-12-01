import numpy as np
import matplotlib.pyplot as plt

# Definir la función del problema 3
def f(x):
    return x**3 - (x**2) * np.exp(-0.5*x) - 3*x + 1

# Derivada de la función (para Newton-Raphson)
def df(x):
    # Derivada de x^3: 3x^2
    # Derivada de -x^2*e^(-0.5x): usar regla del producto
    # d/dx[-x^2*e^(-0.5x)] = -2x*e^(-0.5x) + 0.5*x^2*e^(-0.5x)
    # Derivada de -3x: -3
    term1 = 3*x**2
    term2 = -2*x*np.exp(-0.5*x) + 0.5*x**2*np.exp(-0.5*x)
    term3 = -3
    return term1 + term2 + term3

# 1. MÉTODO DE BISECCIÓN
def bisection_method(f, a, b, tol=1e-6, max_iter=100):
    """Método de bisección para encontrar raíces"""
    if f(a) * f(b) >= 0:
        return None, []
    
    iterations = []
    for i in range(max_iter):
        c = (a + b) / 2
        iterations.append((i+1, a, b, c, f(c)))
        
        if abs(f(c)) < tol or (b - a) < tol:
            break
        
        if f(a) * f(c) < 0:
            b = c
        else:
            a = c
    
    return c, iterations

# 2. MÉTODO DE NEWTON-RAPHSON
def newton_method(f, df, x0, tol=1e-6, max_iter=100):
    """Método de Newton-Raphson para encontrar raíces"""
    x = x0
    iterations = []
    
    for i in range(max_iter):
        fx = f(x)
        dfx = df(x)
        
        if abs(dfx) < 1e-12:
            break
            
        x_new = x - fx / dfx
        iterations.append((i+1, x, fx, dfx, x_new))
        
        if abs(x_new - x) < tol and abs(f(x_new)) < tol:
            x = x_new
            break
            
        x = x_new
    
    return x, iterations

# 3. MÉTODO DE LA SECANTE
def secant_method(f, x0, x1, tol=1e-6, max_iter=100):
    """Método de la secante para encontrar raíces"""
    iterations = []
    
    for i in range(max_iter):
        fx0 = f(x0)
        fx1 = f(x1)
        
        if abs(fx1 - fx0) < 1e-12:
            break
            
        x_new = x1 - fx1 * (x1 - x0) / (fx1 - fx0)
        iterations.append((i+1, x0, x1, fx0, fx1, x_new))
        
        if abs(x_new - x1) < tol and abs(f(x_new)) < tol:
            break
            
        x0, x1 = x1, x_new
    
    return x_new, iterations

# ANÁLISIS PRELIMINAR DE LA FUNCIÓN
print("=" * 80)
print("ANALISIS DE LA FUNCION: x^3 - x^2*e^(-0.5x) - 3x + 1 = 0")
print("=" * 80)

print("\nCaracteristicas de la funcion:")
print("1. Polinomio cubico: x^3")
print("2. Termino exponencial negativo: -x^2*e^(-0.5x)")
print("3. Termino lineal: -3x")
print("4. Constante: +1")
print("\nPara x grande positivo, e^(-0.5x) -> 0, entonces f(x) se aproxima a x^3 - 3x + 1")
print("Para x grande negativo, e^(-0.5x) crece exponencialmente")

# Evaluar la función en puntos clave
print("\nTabla de valores de f(x):")
print("-" * 60)
print(f"{'x':>8} {'f(x)':>15} {'Signo':>10}")
print("-" * 60)

test_points = [-5, -3, -2, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 5]
for x in test_points:
    fx = f(x)
    sign = "+" if fx > 0 else "-" if fx < 0 else "0"
    print(f"{x:>8} {fx:>15.6f} {sign:>10}")

# Búsqueda de intervalos con cambio de signo
print("\n\nBUSQUEDA DE INTERVALOS CON CAMBIO DE SIGNO:")
print("-" * 60)

x_min, x_max = -5, 5
n_intervals = 100
x_test = np.linspace(x_min, x_max, n_intervals)
sign_changes = []

for i in range(len(x_test)-1):
    x1, x2 = x_test[i], x_test[i+1]
    f1, f2 = f(x1), f(x2)
    
    if f1 * f2 < 0:
        sign_changes.append((x1, x2, f1, f2))
        print(f"Cambio de signo entre {x1:6.2f} y {x2:6.2f}")
        print(f"  f({x1:.2f}) = {f1:10.6f}, f({x2:.2f}) = {f2:10.6f}")

# RESOLUCIÓN - BUSCAR 3 RAÍCES
print("\n" + "=" * 80)
print("BUSQUEDA DE LAS TRES RAICES")
print("=" * 80)

# Lista para almacenar todas las raíces encontradas
all_roots = []
all_iterations = []

if len(sign_changes) >= 3:
    print(f"Se encontraron {len(sign_changes)} intervalos con cambio de signo.")
    print("Usando los primeros 3 intervalos para encontrar las 3 raices.")
    
    # Tomar los primeros 3 intervalos
    intervals_to_use = sign_changes[:3]
else:
    print(f"Solo se encontraron {len(sign_changes)} intervalo(s) con cambio de signo.")
    print("Usando todos los intervalos encontrados.")
    intervals_to_use = sign_changes

# Aplicar los tres métodos en cada intervalo
for idx, (a, b, f1, f2) in enumerate(intervals_to_use):
    print(f"\n{'='*60}")
    print(f"RAIZ {idx+1} - Intervalo [{a:.3f}, {b:.3f}]")
    print(f"{'='*60}")
    
    # Método de Bisección
    root_bis, iter_bis = bisection_method(f, a, b)
    if root_bis is not None:
        print(f"\na) METODO DE BISECCION:")
        print(f"   Raiz encontrada: {root_bis:.8f}")
        print(f"   f(raiz) = {f(root_bis):.2e}")
        print(f"   Iteraciones: {len(iter_bis)}")
    else:
        print(f"\na) METODO DE BISECCION: No converge en este intervalo")
    
    # Método de Newton-Raphson (punto inicial = punto medio)
    x0_newton = (a + b) / 2
    root_newton, iter_newton = newton_method(f, df, x0_newton)
    print(f"\nb) METODO DE NEWTON-RAPHSON (x0 = {x0_newton:.3f}):")
    print(f"   Raiz encontrada: {root_newton:.8f}")
    print(f"   f(raiz) = {f(root_newton):.2e}")
    print(f"   Iteraciones: {len(iter_newton)}")
    
    # Método de la Secante
    x0_sec, x1_sec = a, b
    root_sec, iter_sec = secant_method(f, x0_sec, x1_sec)
    print(f"\nc) METODO DE LA SECANTE (x0 = {x0_sec:.3f}, x1 = {x1_sec:.3f}):")
    print(f"   Raiz encontrada: {root_sec:.8f}")
    print(f"   f(raiz) = {f(root_sec):.2e}")
    print(f"   Iteraciones: {len(iter_sec)}")
    
    # Elegir la mejor raíz (promedio de los tres métodos si están cerca)
    roots_in_interval = []
    if root_bis is not None:
        roots_in_interval.append(root_bis)
    roots_in_interval.append(root_newton)
    roots_in_interval.append(root_sec)
    
    # Calcular el promedio si los valores son cercanos
    if len(roots_in_interval) > 0:
        avg_root = np.mean(roots_in_interval)
        # Verificar si es una nueva raíz (no duplicada)
        is_new = True
        for existing_root in all_roots:
            if abs(avg_root - existing_root) < 0.1:
                is_new = False
                break
        if is_new:
            all_roots.append(avg_root)
            print(f"\nRaiz promedio para este intervalo: {avg_root:.8f}")
    
    # Guardar iteraciones para análisis posterior
    all_iterations.append({
        'interval': (a, b),
        'bisection': iter_bis if root_bis is not None else [],
        'newton': iter_newton,
        'secant': iter_sec
    })

# BÚSQUEDA ADICIONAL DE RAÍCES
print("\n" + "=" * 80)
print("BUSQUEDA ADICIONAL DE RAICES")
print("=" * 80)

# Si no encontramos 3 raíces, buscar más
if len(all_roots) < 3:
    print(f"\nSolo se encontraron {len(all_roots)} raices. Buscando mas...")
    
    # Definir rangos adicionales para buscar
    additional_ranges = [(-6, -4), (-1, 0.5), (0.5, 1.5), (2, 4), (4, 6)]
    
    for a, b in additional_ranges:
        print(f"\nBuscando en [{a}, {b}]...")
        try:
            root_temp, iter_temp = bisection_method(f, a, b)
            if root_temp is not None:
                # Verificar si es una raíz nueva
                is_new = True
                for existing_root in all_roots:
                    if abs(root_temp - existing_root) < 0.1:
                        is_new = False
                        break
                if is_new:
                    all_roots.append(root_temp)
                    print(f"  Nueva raiz encontrada: {root_temp:.8f}")
                    print(f"  f(raiz) = {f(root_temp):.2e}")
                    
                    # Aplicar Newton y Secante también
                    x0_newton = (a + b) / 2
                    root_newton_temp, _ = newton_method(f, df, x0_newton)
                    root_sec_temp, _ = secant_method(f, a, b)
                    
                    print(f"  Newton: {root_newton_temp:.8f}")
                    print(f"  Secante: {root_sec_temp:.8f}")
        except:
            continue

# Si aún no tenemos 3 raíces, usar Newton con diferentes puntos iniciales
if len(all_roots) < 3:
    print("\n\nUsando Newton-Raphson con diferentes puntos iniciales...")
    initial_guesses = [-3, -1, 0, 0.5, 1, 2, 3]
    
    for guess in initial_guesses:
        print(f"\nProbando Newton con x0 = {guess}:")
        try:
            root_newton_temp, _ = newton_method(f, df, guess)
            # Verificar si es una nueva raíz
            is_new = True
            for existing_root in all_roots:
                if abs(root_newton_temp - existing_root) < 0.1:
                    is_new = False
                    break
            if is_new:
                all_roots.append(root_newton_temp)
                print(f"  Nueva raiz encontrada: {root_newton_temp:.8f}")
                print(f"  f(raiz) = {f(root_newton_temp):.2e}")
        except:
            continue

# ORDENAR Y MOSTRAR LAS RAÍCES ENCONTRADAS
all_roots.sort()
print("\n" + "=" * 80)
print("RESUMEN DE RAICES ENCONTRADAS")
print("=" * 80)

print(f"\nSe encontraron {len(all_roots)} raices:")
for i, root in enumerate(all_roots, 1):
    print(f"\nRaiz {i}: x = {root:.8f}")
    print(f"  f(x) = {f(root):.10f}")
    print(f"  Verificacion: {root:.3f}^3 - {root:.3f}^2*e^(-0.5*{root:.3f}) - 3*{root:.3f} + 1 = {f(root):.10f}")

# GRÁFICA DE LA FUNCIÓN
print("\n" + "=" * 80)
print("GRAFICA DE LA FUNCION")
print("=" * 80)

# Crear datos para la gráfica
x_vals = np.linspace(-4, 5, 1000)
y_vals = f(x_vals)

# Crear la figura
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Gráfica 1: Función completa
ax1 = axes[0, 0]
ax1.plot(x_vals, y_vals, 'b-', linewidth=2, label='f(x) = x^3 - x^2*e^(-0.5x) - 3x + 1')
ax1.axhline(y=0, color='k', linestyle='-', alpha=0.3)
ax1.axvline(x=0, color='k', linestyle='-', alpha=0.3)
ax1.grid(True, alpha=0.3)
ax1.set_xlabel('x')
ax1.set_ylabel('f(x)')
ax1.set_title('Funcion completa')
ax1.legend()
ax1.set_xlim([-4, 5])
ax1.set_ylim([-10, 10])

# Marcar las raíces encontradas
if all_roots:
    colors = ['red', 'green', 'blue', 'orange', 'purple']
    for i, root in enumerate(all_roots):
        if i < len(colors):
            ax1.plot(root, 0, 'o', markersize=10, color=colors[i], label=f'Raiz {i+1}: x={root:.3f}')
            ax1.plot([root, root], [0, f(root)], '--', color=colors[i], alpha=0.5)

# Gráfica 2: Función y su derivada
ax2 = axes[0, 1]
x_vals_deriv = np.linspace(-3, 4, 500)
y_vals_f = f(x_vals_deriv)
y_vals_df = df(x_vals_deriv)

ax2.plot(x_vals_deriv, y_vals_f, 'b-', linewidth=2, label='f(x)')
ax2.plot(x_vals_deriv, y_vals_df, 'r-', linewidth=2, label='df(x)')
ax2.axhline(y=0, color='k', linestyle='-', alpha=0.3)
ax2.grid(True, alpha=0.3)
ax2.set_xlabel('x')
ax2.set_ylabel('Valor')
ax2.set_title('Funcion y su derivada')
ax2.legend()
ax2.set_xlim([-3, 4])
ax2.set_ylim([-10, 15])

# Gráfica 3: Zoom cerca de raíces negativas (si existen)
ax3 = axes[1, 0]
negative_roots = [r for r in all_roots if r < 0]
if negative_roots:
    min_root = min(negative_roots)
    zoom_range = 1.5
    x_zoom = np.linspace(min_root - zoom_range, min_root + zoom_range, 500)
    y_zoom = f(x_zoom)
    
    ax3.plot(x_zoom, y_zoom, 'b-', linewidth=2)
    ax3.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax3.grid(True, alpha=0.3)
    ax3.set_xlabel('x')
    ax3.set_ylabel('f(x)')
    ax3.set_title(f'Zoom cerca de raiz negativa (x = {min_root:.3f})')
    
    for root in negative_roots:
        if min_root - zoom_range < root < min_root + zoom_range:
            ax3.plot(root, 0, 'ro', markersize=10)
            ax3.plot(root, f(root), 'bo', markersize=8)
    
    ax3.set_ylim([-2, 2])
else:
    # Si no hay raíces negativas, mostrar comportamiento para x pequeño
    x_small = np.linspace(-1, 2, 500)
    y_small = f(x_small)
    
    ax3.plot(x_small, y_small, 'b-', linewidth=2)
    ax3.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax3.grid(True, alpha=0.3)
    ax3.set_xlabel('x')
    ax3.set_ylabel('f(x)')
    ax3.set_title('Comportamiento cerca de x=0')
    ax3.set_ylim([-5, 5])

# Gráfica 4: Zoom cerca de raíces positivas (si existen)
ax4 = axes[1, 1]
positive_roots = [r for r in all_roots if r > 0]
if positive_roots:
    # Tomar la primera raíz positiva
    for pos_root in positive_roots:
        zoom_range = 1.0
        x_zoom = np.linspace(pos_root - zoom_range, pos_root + zoom_range, 500)
        y_zoom = f(x_zoom)
        
        ax4.plot(x_zoom, y_zoom, 'b-', linewidth=2)
        ax4.axhline(y=0, color='k', linestyle='-', alpha=0.3)
        ax4.grid(True, alpha=0.3)
        ax4.set_xlabel('x')
        ax4.set_ylabel('f(x)')
        ax4.set_title(f'Zoom cerca de raiz positiva (x = {pos_root:.3f})')
        
        ax4.plot(pos_root, 0, 'go', markersize=10)
        ax4.plot(pos_root, f(pos_root), 'bo', markersize=8)
        
        ax4.set_ylim([-1, 1])
        break  # Solo mostrar zoom para la primera raíz positiva
else:
    # Si no hay raíces positivas, mostrar comportamiento para x grande
    x_large = np.linspace(2, 5, 500)
    y_large = f(x_large)
    
    ax4.plot(x_large, y_large, 'b-', linewidth=2)
    ax4.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax4.grid(True, alpha=0.3)
    ax4.set_xlabel('x')
    ax4.set_ylabel('f(x)')
    ax4.set_title('Comportamiento para x positivo')
    ax4.set_ylim([-5, 20])

plt.tight_layout()
plt.show()

# ANÁLISIS DETALLADO DE CADA RAÍZ
print("\n" + "=" * 80)
print("ANALISIS DETALLADO DE CADA RAIZ")
print("=" * 80)

for i, root in enumerate(all_roots, 1):
    print(f"\n{'='*60}")
    print(f"RAIZ {i}: x = {root:.8f}")
    print(f"{'='*60}")
    
    print(f"\nVerificacion numerica:")
    print(f"f({root:.8f}) = {f(root):.10f}")
    
    print(f"\nCalculo paso a paso:")
    print(f"x^3 = {root**3:.6f}")
    print(f"x^2 = {root**2:.6f}")
    print(f"e^(-0.5x) = {np.exp(-0.5*root):.6f}")
    print(f"x^2 * e^(-0.5x) = {root**2 * np.exp(-0.5*root):.6f}")
    print(f"3x = {3*root:.6f}")
    print(f"\nTotal: {root**3:.6f} - {root**2 * np.exp(-0.5*root):.6f} - {3*root:.6f} + 1 = {f(root):.10f}")
    
    print(f"\nDerivada en la raiz:")
    print(f"df({root:.8f}) = {df(root):.8f}")
    
    # Análisis de estabilidad
    if abs(df(root)) < 0.1:
        print("NOTA: Derivada cercana a cero - posible raiz multiple")
    else:
        print("Derivada significativamente diferente de cero - raiz simple")

# COMPARACIÓN DE MÉTODOS
print("\n" + "=" * 80)
print("COMPARACION DE METODOS NUMERICOS")
print("=" * 80)

if all_iterations:
    print("\nResumen de iteraciones por metodo:")
    print("-" * 60)
    print(f"{'Intervalo':<20} {'Biseccion':<12} {'Newton':<12} {'Secante':<12}")
    print("-" * 60)
    
    for i, iter_data in enumerate(all_iterations):
        a, b = iter_data['interval']
        bis_iter = len(iter_data['bisection']) if iter_data['bisection'] else 0
        new_iter = len(iter_data['newton'])
        sec_iter = len(iter_data['secant'])
        
        print(f"[{a:.2f}, {b:.2f}]:    {bis_iter:<12} {new_iter:<12} {sec_iter:<12}")

print("\nConclusiones sobre los metodos:")
print("1. Biseccion: Mas lento pero garantizado si hay cambio de signo")
print("2. Newton-Raphson: Mas rapido pero necesita derivada y buena estimacion inicial")
print("3. Secante: Velocidad intermedia, no necesita derivada")

# CONCLUSIÓN FINAL
print("\n" + "=" * 80)
print("CONCLUSION FINAL - EJERCICIO 3")
print("=" * 80)

print("\nEcuacion: x^3 - x^2*e^(-0.5x) - 3x = -1")
print("Forma equivalente: x^3 - x^2*e^(-0.5x) - 3x + 1 = 0")

if len(all_roots) >= 3:
    print(f"\nSe encontraron las 3 raices requeridas:")
    for i, root in enumerate(all_roots[:3], 1):
        print(f"Raiz {i}: x = {root:.8f}")
    
    print("\nVerificacion de las 3 raices:")
    print("Raiz 1: f(x1) =", f(all_roots[0]))
    print("Raiz 2: f(x2) =", f(all_roots[1]))
    print("Raiz 3: f(x3) =", f(all_roots[2]))
    
    print("\nPropiedades:")
    print("1. Por el Teorema Fundamental del Algebra, un polinomio cubico")
    print("   tiene exactamente 3 raices (reales o complejas)")
    print("2. La presencia del termino exponencial modifica el comportamiento")
    print("   pero no cambia el numero de raices")
    
elif len(all_roots) > 0:
    print(f"\nSe encontraron {len(all_roots)} raices (se requieren 3):")
    for i, root in enumerate(all_roots, 1):
        print(f"Raiz {i}: x = {root:.8f}")
    
    print("\nPosibles razones para no encontrar 3 raices:")
    print("1. Algunas raices pueden ser complejas")
    print("2. Algunas raices pueden estar fuera del rango de busqueda")
    print("3. Multiplicidad de raices (raices dobles o triples)")
else:
    print("\nNo se encontraron raices reales en el rango analizado.")

# TABLAS DE ITERACIONES
print("\n" + "=" * 80)
print("TABLAS DE ITERACIONES (primeras 5 iteraciones)")
print("=" * 80)

if all_iterations:
    for idx, iter_data in enumerate(all_iterations):
        if idx < len(all_roots):
            print(f"\nRAIZ {idx+1} (x = {all_roots[idx]:.6f})")
            
            # Tabla de Bisección
            if iter_data['bisection'] and len(iter_data['bisection']) > 0:
                print("\nMetodo de Biseccion:")
                print("-" * 70)
                print(f"{'Iter':<6} {'a':<12} {'b':<12} {'c':<12} {'f(c)':<15}")
                print("-" * 70)
                for i, (iter_num, a, b, c, fc) in enumerate(iter_data['bisection'][:5]):
                    print(f"{iter_num:<6} {a:<12.8f} {b:<12.8f} {c:<12.8f} {fc:<15.6e}")
                if len(iter_data['bisection']) > 5:
                    print(f"... y {len(iter_data['bisection'])-5} iteraciones mas")
            
            # Tabla de Newton-Raphson
            if iter_data['newton']:
                print("\nMetodo de Newton-Raphson:")
                print("-" * 70)
                print(f"{'Iter':<6} {'x_n':<12} {'f(x_n)':<15} {'df(x_n)':<15} {'x_n+1':<12}")
                print("-" * 70)
                for i, (iter_num, xn, fxn, dfxn, xn1) in enumerate(iter_data['newton'][:5]):
                    print(f"{iter_num:<6} {xn:<12.8f} {fxn:<15.6e} {dfxn:<15.6e} {xn1:<12.8f}")
                if len(iter_data['newton']) > 5:
                    print(f"... y {len(iter_data['newton'])-5} iteraciones mas")
            
            # Tabla de Secante
            if iter_data['secant']:
                print("\nMetodo de la Secante:")
                print("-" * 85)
                print(f"{'Iter':<6} {'x_n-1':<12} {'x_n':<12} {'f(x_n-1)':<15} {'f(x_n)':<15} {'x_n+1':<12}")
                print("-" * 85)
                for i, (iter_num, x0, x1, fx0, fx1, x_new) in enumerate(iter_data['secant'][:5]):
                    print(f"{iter_num:<6} {x0:<12.8f} {x1:<12.8f} {fx0:<15.6e} {fx1:<15.6e} {x_new:<12.8f}")
                if len(iter_data['secant']) > 5:
                    print(f"... y {len(iter_data['secant'])-5} iteraciones mas")

print("\n" + "=" * 80)
print("FIN DEL ANALISIS - EJERCICIO 3")
print("=" * 80)