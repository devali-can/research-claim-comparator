# Çok adımlı sorular için yeniden sıralama destekli RAG

Bu proje, çok adımlı sorular için ilgili kanıt parçalarının
getirilmesini iyileştirmeyi amaçlar.

Belgeler 256 tokenlık parçalara ayrılır. Sorgu ve parçalar aynı
embedding modeliyle temsil edilir. Cosine similarity kullanılarak
ilk 20 parça getirilir; bge-reranker-large ile yeniden sıralanarak
son top-K parça seçilir.

Hipotez: Aynı aday havuzu ve aynı K değeri kullanıldığında,
yeniden sıralama eklemek yalnızca embedding benzerliğiyle
sıralamaya göre ilgili kanıtların getirilme başarısını artırır.

Katkı iddiası: Bu proje, çok adımlı sorularda önce embedding
benzerliğiyle 20 aday getiren, ardından yeniden sıralamayla
top-K kanıt seçen iki aşamalı bir retrieval yaklaşımı sunar.
