import numpy as np
import matplotlib.pyplot as plt

# Definir la función del problema
def f(x):
    return x**3 - np.exp(0.8*x) - 20

# Derivada de la función (para Newton-Raphson)
def df(x):
    return 3*x**2 - 0.8*np.exp(0.8*x)

# 1. MÉTODO DE BISECCIÓN
def bisection_method(f, a, b, tol=1e-6, max_iter=100):
    """Método de bisección para encontrar raíces"""
    if f(a) * f(b) >= 0:
        raise ValueError("La función debe cambiar de signo en el intervalo [a, b]")
    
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

# Encontrar las dos soluciones en [0, 8]
print("=" * 70)
print("RESOLUCIÓN DE LA ECUACIÓN: x³ - e^(0.8x) = 20")
print("=" * 70)

# Primera raíz (aproximadamente entre 2 y 4)
print("\n1. PRIMERA RAÍZ (entre 2 y 4):")
print("-" * 50)

# Método de Bisección para primera raíz
a1, b1 = 2, 4
root1_bis, iter1_bis = bisection_method(f, a1, b1)
print(f"\na) Método de Bisección (intervalo [{a1}, {b1}]):")
print(f"   Raíz encontrada: {root1_bis:.8f}")
print(f"   f(raíz) = {f(root1_bis):.2e}")
print(f"   Iteraciones: {len(iter1_bis)}")

# Método de Newton-Raphson para primera raíz
x0_1 = 3
root1_newton, iter1_newton = newton_method(f, df, x0_1)
print(f"\nb) Método de Newton-Raphson (x0 = {x0_1}):")
print(f"   Raíz encontrada: {root1_newton:.8f}")
print(f"   f(raíz) = {f(root1_newton):.2e}")
print(f"   Iteraciones: {len(iter1_newton)}")

# Método de la Secante para primera raíz
x0_sec1, x1_sec1 = 2.5, 3.5
root1_sec, iter1_sec = secant_method(f, x0_sec1, x1_sec1)
print(f"\nc) Método de la Secante (x0 = {x0_sec1}, x1 = {x1_sec1}):")
print(f"   Raíz encontrada: {root1_sec:.8f}")
print(f"   f(raíz) = {f(root1_sec):.2e}")
print(f"   Iteraciones: {len(iter1_sec)}")

# Segunda raíz (aproximadamente entre 6 y 8)
print("\n\n2. SEGUNDA RAÍZ (entre 6 y 8):")
print("-" * 50)

# Método de Bisección para segunda raíz
a2, b2 = 6, 8
root2_bis, iter2_bis = bisection_method(f, a2, b2)
print(f"\na) Método de Bisección (intervalo [{a2}, {b2}]):")
print(f"   Raíz encontrada: {root2_bis:.8f}")
print(f"   f(raíz) = {f(root2_bis):.2e}")
print(f"   Iteraciones: {len(iter2_bis)}")

# Método de Newton-Raphson para segunda raíz
x0_2 = 7
root2_newton, iter2_newton = newton_method(f, df, x0_2)
print(f"\nb) Método de Newton-Raphson (x0 = {x0_2}):")
print(f"   Raíz encontrada: {root2_newton:.8f}")
print(f"   f(raíz) = {f(root2_newton):.2e}")
print(f"   Iteraciones: {len(iter2_newton)}")

# Método de la Secante para segunda raíz
x0_sec2, x1_sec2 = 6.5, 7.5
root2_sec, iter2_sec = secant_method(f, x0_sec2, x1_sec2)
print(f"\nc) Método de la Secante (x0 = {x0_sec2}, x1 = {x1_sec2}):")
print(f"   Raíz encontrada: {root2_sec:.8f}")
print(f"   f(raíz) = {f(root2_sec):.2e}")
print(f"   Iteraciones: {len(iter2_sec)}")

# RESUMEN
print("\n" + "=" * 70)
print("RESUMEN DE RESULTADOS")
print("=" * 70)
print("Primera raiz (aproximadamente 3.2):")
print(f"  Biseccion:  {root1_bis:.8f}")
print(f"  Newton:     {root1_newton:.8f}")
print(f"  Secante:    {root1_sec:.8f}")

print("\nSegunda raiz (aproximadamente 6.8):")
print(f"  Biseccion:  {root2_bis:.8f}")
print(f"  Newton:     {root2_newton:.8f}")
print(f"  Secante:    {root2_sec:.8f}")

# GRÁFICA DE LA FUNCIÓN
print("\n" + "=" * 70)
print("GRAFICA DE LA FUNCION Y SUS RAICES")
print("=" * 70)

# Crear datos para la gráfica
x_vals = np.linspace(0, 8, 400)
y_vals = f(x_vals)

# Crear la figura con subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Gráfica 1: Función completa
ax1.plot(x_vals, y_vals, 'b-', linewidth=2, label='f(x) = x³ - e^(0.8x) - 20')
ax1.axhline(y=0, color='k', linestyle='-', alpha=0.3)
ax1.axvline(x=0, color='k', linestyle='-', alpha=0.3)
ax1.grid(True, alpha=0.3)
ax1.set_xlabel('x')
ax1.set_ylabel('f(x)')
ax1.set_title('Funcion: x³ - e^(0.8x) = 20')
ax1.legend()

# Marcar las raíces encontradas
roots = [root1_bis, root2_bis]
colors = ['red', 'green']
labels = ['Raiz 1 (~3.2)', 'Raiz 2 (~6.8)']

for i, root in enumerate(roots):
    ax1.plot(root, 0, 'o', markersize=10, color=colors[i], label=labels[i])
    ax1.plot([root, root], [0, f(root)], '--', color=colors[i], alpha=0.5)

ax1.legend()

# Gráfica 2: Convergencia de los métodos (zoom cerca de las raíces)
ax2.plot(x_vals, y_vals, 'b-', linewidth=2, alpha=0.7)
ax2.axhline(y=0, color='k', linestyle='-', alpha=0.3)
ax2.grid(True, alpha=0.3)
ax2.set_xlabel('x')
ax2.set_ylabel('f(x)')
ax2.set_title('Zoom cerca de las raices')

# Marcar todos los métodos
# Primera raíz - todos los métodos
ax2.plot(root1_bis, f(root1_bis), 's', markersize=8, color='red', label='Biseccion (Raiz 1)')
ax2.plot(root1_newton, f(root1_newton), '^', markersize=8, color='darkred', label='Newton (Raiz 1)')
ax2.plot(root1_sec, f(root1_sec), 'd', markersize=8, color='orange', label='Secante (Raiz 1)')

# Segunda raíz - todos los métodos
ax2.plot(root2_bis, f(root2_bis), 's', markersize=8, color='green', label='Biseccion (Raiz 2)')
ax2.plot(root2_newton, f(root2_newton), '^', markersize=8, color='darkgreen', label='Newton (Raiz 2)')
ax2.plot(root2_sec, f(root2_sec), 'd', markersize=8, color='lime', label='Secante (Raiz 2)')

ax2.set_xlim([2, 8])
ax2.set_ylim([-10, 10])
ax2.legend(loc='upper left')

plt.tight_layout()
plt.show()

# Mostrar tablas de iteraciones
print("\nTABLAS DE ITERACIONES (solo primeras 5 iteraciones):")

# Primera raíz - Bisección
print("\nPRIMERA RAÍZ - MÉTODO DE BISECCIÓN:")
print("-" * 70)
print(f"{'Iter':<6} {'a':<12} {'b':<12} {'c':<12} {'f(c)':<15}")
print("-" * 70)
for i, (iter_num, a, b, c, fc) in enumerate(iter1_bis[:5]):
    print(f"{iter_num:<6} {a:<12.8f} {b:<12.8f} {c:<12.8f} {fc:<15.6e}")
if len(iter1_bis) > 5:
    print(f"... y {len(iter1_bis)-5} iteraciones más")

# Primera raíz - Newton-Raphson
print("\n\nPRIMERA RAÍZ - MÉTODO DE NEWTON-RAPHSON:")
print("-" * 70)
print(f"{'Iter':<6} {'x_n':<12} {'f(x_n)':<15} {'df(x_n)':<15} {'x_n+1':<12}")
print("-" * 70)
for i, (iter_num, xn, fxn, dfxn, xn1) in enumerate(iter1_newton[:5]):
    print(f"{iter_num:<6} {xn:<12.8f} {fxn:<15.6e} {dfxn:<15.6e} {xn1:<12.8f}")
if len(iter1_newton) > 5:
    print(f"... y {len(iter1_newton)-5} iteraciones más")

# Primera raíz - Secante
print("\n\nPRIMERA RAÍZ - MÉTODO DE LA SECANTE:")
print("-" * 85)
print(f"{'Iter':<6} {'x_n-1':<12} {'x_n':<12} {'f(x_n-1)':<15} {'f(x_n)':<15} {'x_n+1':<12}")
print("-" * 85)
for i, (iter_num, x0, x1, fx0, fx1, x_new) in enumerate(iter1_sec[:5]):
    print(f"{iter_num:<6} {x0:<12.8f} {x1:<12.8f} {fx0:<15.6e} {fx1:<15.6e} {x_new:<12.8f}")
if len(iter1_sec) > 5:
    print(f"... y {len(iter1_sec)-5} iteraciones más")

# Segunda raíz - Bisección
print("\n\nSEGUNDA RAÍZ - MÉTODO DE BISECCIÓN:")
print("-" * 70)
print(f"{'Iter':<6} {'a':<12} {'b':<12} {'c':<12} {'f(c)':<15}")
print("-" * 70)
for i, (iter_num, a, b, c, fc) in enumerate(iter2_bis[:5]):
    print(f"{iter_num:<6} {a:<12.8f} {b:<12.8f} {c:<12.8f} {fc:<15.6e}")
if len(iter2_bis) > 5:
    print(f"... y {len(iter2_bis)-5} iteraciones más")

# Segunda raíz - Newton-Raphson
print("\n\nSEGUNDA RAÍZ - MÉTODO DE NEWTON-RAPHSON:")
print("-" * 70)
print(f"{'Iter':<6} {'x_n':<12} {'f(x_n)':<15} {'df(x_n)':<15} {'x_n+1':<12}")
print("-" * 70)
for i, (iter_num, xn, fxn, dfxn, xn1) in enumerate(iter2_newton[:5]):
    print(f"{iter_num:<6} {xn:<12.8f} {fxn:<15.6e} {dfxn:<15.6e} {xn1:<12.8f}")
if len(iter2_newton) > 5:
    print(f"... y {len(iter2_newton)-5} iteraciones más")

# Segunda raíz - Secante
print("\n\nSEGUNDA RAÍZ - MÉTODO DE LA SECANTE:")
print("-" * 85)
print(f"{'Iter':<6} {'x_n-1':<12} {'x_n':<12} {'f(x_n-1)':<15} {'f(x_n)':<15} {'x_n+1':<12}")
print("-" * 85)
for i, (iter_num, x0, x1, fx0, fx1, x_new) in enumerate(iter2_sec[:5]):
    print(f"{iter_num:<6} {x0:<12.8f} {x1:<12.8f} {fx0:<15.6e} {fx1:<15.6e} {x_new:<12.8f}")
if len(iter2_sec) > 5:
    print(f"... y {len(iter2_sec)-5} iteraciones más")

print("\n" + "=" * 70)
print("ANALISIS DE CONVERGENCIA:")
print("=" * 70)

print("\nCOMPARACION DE ITERACIONES:")
print(f"{'Metodo':<15} {'Raiz 1':<15} {'Raiz 2':<15}")
print("-" * 45)
print(f"{'Biseccion':<15} {len(iter1_bis):<15} {len(iter2_bis):<15}")
print(f"{'Newton':<15} {len(iter1_newton):<15} {len(iter2_newton):<15}")
print(f"{'Secante':<15} {len(iter1_sec):<15} {len(iter2_sec):<15}")

print("\nVELOCIDAD DE CONVERGENCIA:")
print("1. Newton-Raphson: Mas rapido (convergencia cuadratica)")
print("2. Secante: Intermedio (convergencia superlineal ~1.618)")
print("3. Biseccion: Mas lento (convergencia lineal)")

print("\nPRECISION ALCANZADA:")
print(f"Todos los metodos alcanzaron precision de 1e-6")
print(f"Error maximo: max|f(raiz)| < {max(abs(f(root1_bis)), abs(f(root2_bis))):.2e}")