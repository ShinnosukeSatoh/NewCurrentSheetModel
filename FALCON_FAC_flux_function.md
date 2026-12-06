# FALCON に FAC を組み込むための磁束関数による定式化（覚え書き）

本論文では扱わない、将来の改良に向けたメモ。

## 1. 問題設定：循環に見えるもの

FAC は磁力線に沿って流れるので、FAC が流れる場所は磁力線の構造で決まる。一方で FALCON は、その磁力線の構造を再現するためのモデルである。したがって、FAC を FALCON に組み込むと循環が生じるように見える。

## 2. 軸対称では循環は切れている

軸対称のもとでは、電流と磁場の成分が次のように分離する。

| 電流 | 作る磁場 |
|---|---|
| 方位角電流 $J_\varphi$ | ポロイダル場 $(B_\rho, B_z)$ のみ |
| ポロイダル電流 $(J_\rho, J_z)$：FAC と動径電流 | トロイダル場 $B_\varphi$ のみ |

FAC の位置を決めるのは、子午面に投影した磁力線の形、すなわちポロイダル場である。これを作るのは内部磁場と $J_\varphi$ だけである。FAC と動径電流は $B_\varphi$（掃き戻し）を作るだけで、子午面上の磁力線の形は変えない。したがって次の順序で、循環なしに計算できる。

1. 内部磁場と $J_\varphi$ からポロイダル場を求める（FALCON が既に行っていること）
2. ポロイダル場から磁力線の形（磁束関数 $\psi$）を求める
3. $\psi$ の関数として FAC と $B_\varphi$ を与える

## 3. 磁束関数

### 3.1 定義

電流シート円筒座標 $(\rho, \varphi, z)$ を用い、長さは $R_{\rm J}$ で規格化する。$\mathbf{B}_{\rm pol} = \nabla\times(A_\varphi\hat{\boldsymbol\varphi})$ に対して $\psi \equiv \rho A_\varphi$ と定義すると、

$$
B_\rho = -\frac{1}{\rho}\frac{\partial\psi}{\partial z},\qquad
B_z = \frac{1}{\rho}\frac{\partial\psi}{\partial\rho},\qquad
\mathbf{B}_{\rm pol} = \frac{\nabla\psi\times\hat{\boldsymbol\varphi}}{\rho}
$$

となる。$\mathbf{B}\cdot\nabla\psi = 0$ なので、子午面上の磁力線は $\psi$ の等高線である。長さを $R_{\rm J}$ で規格化しているので、$\psi$ の単位は [nT·$R_{\rm J}^2$] になる。

### 3.2 双極子

双極子モーメントが $+z$ 向き（木星）の場合、

$$
\psi_{\rm dip}(\rho, z) = B_0\,\frac{\rho^2}{r^3},\qquad r=\sqrt{\rho^2+z^2},\qquad B_0 \simeq |g_1^0| \approx 4.1\times10^5~{\rm nT}
$$

赤道面では $B_z = -B_0/\rho^3$ となり、南向きで正しい。$\psi_{\rm dip} = B_0\sin^2\theta/r$ なので、$L = B_0/\psi$ である。高緯度で惑星に近い点ほど $\psi$ が小さく、遠方の磁力線に乗る。

### 3.3 薄いディスク（Hankel 核 1 項）

式 (11) に $\rho$ を掛けると、

$$
\psi^{\rm thin}_k(\rho, z) = K_k\left[1-\frac{c_k+|z|}{\sqrt{(c_k+|z|)^2+\rho^2}}\right],\qquad K_k \equiv \frac{w_k\,\mu_0\, i_{\varphi,0}}{2}
$$

これを微分すると式 (12)、(13) に一致する。$K_k$ の単位は [nT] である（$i_{\varphi,0}$ は A m$^{-1}$）。

### 3.4 放物線プロファイルの厚いディスク

$u(z') = \frac{3}{4D}\left(1-z'^2/D^2\right)$ と畳み込み、$\psi_k^{\rm thick} = \int_{-D}^{D}u(z')\,\psi^{\rm thin}_k(\rho, z-z')\,dz'$ を求める。$\int u\,dz' = 1$ を使うと、残る積分は $s/\sqrt{s^2+\rho^2}$ に多項式を掛けたものになり、閉じた形で書ける。

補助関数を次のように定義する。

$$
G(s; a, \rho) = R\left(D^2 - a^2 + \tfrac{2}{3}\rho^2 - \tfrac{1}{3}s^2 + a s\right) - a\rho^2\ln(s+R),\qquad R=\sqrt{s^2+\rho^2}
$$

**$|z| > D$（シート外）**：$a = c_k+|z|$ とおいて

$$
\psi_k^{\rm thick} = K_k\left\{1-\frac{3}{4D^3}\Big[G(a+D; a,\rho) - G(a-D; a,\rho)\Big]\right\}
$$

**$|z| \le D$（シート内）**：$a_\pm = c_k \pm z$ とおいて

$$
\psi_k^{\rm thick} = K_k\left\{1-\frac{3}{4D^3}\Big[G(c_k+z+D; a_+,\rho) - G(c_k; a_+,\rho) + G(c_k-z+D; a_-,\rho) - G(c_k; a_-,\rho)\Big]\right\}
$$

$z=\pm D$ で両者は連続につながる（シート内の第 2 括弧は $z = D$ でゼロになる）。

**検証**：$c=14$, $D=3.3\sqrt{5/3}$ の 1 項について、$\rho = 2$–30, $z=-9$–10 の範囲で確認した。

- 閉じた形と数値積分（quad）の差は最大 $1.6\times10^{-13}$（$K$ 単位）
- 閉じた形を中心差分で微分した $B_\rho$, $B_z$ と FALCON の式 (15)–(18)（CSField v2 の実装）の差は最大 $1.1\times10^{-9}$（$K$ 単位、差分誤差の範囲）

### 3.5 合計

$$
\psi(\rho, z) = \psi_{\rm dip}(\rho, z) + \sum_k \psi_k^{\rm thick}(\rho, z)
$$

local disc 近似では、$D$ と $i_{\varphi,0}$ をその MLT での値にすればよい。赤道面での $\psi_{\rm eq}(\rho) = \psi(\rho, 0)$ は $d\psi_{\rm eq}/d\rho = \rho B_z(\rho, 0)$ を満たす。したがって、赤道面の $B_z$ が反転しない（常に $B_z<0$）領域では $\psi_{\rm eq}$ は単調に減少し、$\psi \leftrightarrow$ 赤道交差距離が一対一に対応する。

## 4. トロイダル場と電流

### 4.1 シート外（$|z|>D$）

$\rho B_\varphi$ は磁力線に沿って保存されるので、

$$
\rho R_{\rm J} B_\varphi(\rho, z) = -{\rm sgn}(z)\,\frac{\mu_0}{2\pi}\,F\big(\psi(\rho, z)\big)
$$

$F(\psi)$ は、$\psi$ の磁力線より内側（極側）を貫く片半球あたりの正味の FAC である。これはその磁力線の足元における、方位角方向に積分した Pedersen 電流 $I_P$ に等しく、赤道で交差する位置の動径電流（片半球あたり）にも等しい（Cowley & Bunce 2001）。

### 4.2 シート内（$|z|\le D$）

境界値を現行の $z$ 方向の内挿でつなぐ。

$$
B_\varphi(\rho, z) = -\frac{\mu_0 F\big(\psi(\rho, D)\big)}{2\pi\rho R_{\rm J}}\,\frac{z(3D^2-z^2)}{2D^3}
$$

$\psi$ は $z$ について偶関数なので、$\psi(\rho, D) = \psi(\rho, -D)$ である。シート内を流れる片半球あたりの動径電流は $I_\rho(\rho) = F(\psi(\rho, D))$ となる。

**シート内で $F(\psi(\rho,z))$ をそのまま使わない理由**：そうすると、次の 4.3 の関係により至るところ $\mathbf{J}_{\rm pol}\parallel\mathbf{B}_{\rm pol}$ になる。するとシート中心（$\mathbf{B}\approx B_z\hat{z}$）で電流が鉛直方向になり、$B_z$ を横切る動径電流、すなわちトルクを伝える電流が消えてしまう。

### 4.3 電流は自動的に磁力線に沿う

軸対称な $B_\varphi\hat{\boldsymbol\varphi}$ について $\nabla\times(B_\varphi\hat{\boldsymbol\varphi}) = \nabla(\rho B_\varphi)\times\hat{\boldsymbol\varphi}/\rho$ が成り立つ。これと $\mathbf{B}_{\rm pol} = \nabla\psi\times\hat{\boldsymbol\varphi}/\rho$ から、シート外では（有次元量で）

$$
\mathbf{J}_{\rm pol} = -{\rm sgn}(z)\,\frac{F'(\psi)}{2\pi}\,\mathbf{B}_{\rm pol}
$$

となり、電流は磁力線に沿う。北半球で $F$ が外向きに増加する（$F'(\psi)<0$）領域では電流は $\mathbf{B}$ と平行で、電離圏から離れる向き、すなわち上向き FAC になる。また、軸対称な $B_\varphi\hat{\boldsymbol\varphi}$ の回転なので、$\nabla\cdot\mathbf{J}=0$ と $\nabla\cdot\mathbf{B}=0$ は自動的に満たされる。

### 4.4 $F(\psi)$ のパラメータ化の例

$$
F(\psi) = I_0\cdot\frac{1}{2}\left[1+\tanh\frac{\psi_1-\psi}{\Delta\psi_1}\right]\cdot\frac{1}{2}\left[1+\tanh\frac{\psi-\psi_2}{\Delta\psi_2}\right]
$$

- 第 1 因子：上向き FAC による立ち上がり。$\psi_1 = \psi_{\rm eq}(\rho_1)$ とし、たとえば $\rho_1\sim25~R_{\rm J}$ のように赤道距離で指定すると解釈しやすい。
- 第 2 因子：外側の下向き（戻り）FAC。極冠や開いた磁力線では $F\to0$ になる。必要なければ省略してよい。

$F$ の変数は $\psi$ だけなので、評価点ごとに局所的に、しかも解析的に計算できる。磁力線追跡は不要である。

## 5. 本当に難しくなるところ

- **非軸対称**：JRM33 の高次項、MLT 依存性（local disc 近似）、$b_{\rm cross}$ があると、2 節の成分分離は厳密ではなくなる。実用上は、$\psi$ の計算には双極子と軸対称ディスクだけを使うのがよい。電流シート座標の傾き（9.3°）は JRM33 の双極子軸と完全には一致しないが、その差（約 1°）による写像の誤差は主に惑星近傍に限られる。
- **MLT 依存性**：local disc 近似のもとでは、$\psi$ と $F$ を MLT ごとに評価することになる。方位角方向に閉じる電流は陽には表現されない。
- **フィッティング**：$F$ のパラメータと $J_\varphi$ のパラメータが $\psi$ を通じて結合するので、非線形になる。
- **赤道面での $B_z$ の反転**：$B_z>0$ の領域がある（$\psi_{\rm eq}$ が単調でない）と、$\psi$ と赤道距離の対応が一対一でなくなる。フィット領域（$r\le36~R_{\rm J}$）では通常問題にならない。

## 参考

- Cowley, S. W. H., & Bunce, E. J. 2001, Planet. Space Sci., 49, 1067
- Nichols, J., & Cowley, S. 2004, Annales Geophysicae, 22, 1799
