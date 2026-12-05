class Player:
    def __init__(self, name, health):
        self.name = name
        self.health = health
    
    def take_damage(self, damage):
        self.health -= damage
        
        print(f"{self.name} получил {damage} урона. Осталось hp: {self.health}")
    
    def attack(self, target, damage):
        print(f"{self.name} атакует {target.name}")
        
        target.take_damage(damage)
    
player1 = Player("Mc_Celedka", 100)
player2 = Player("Dio Brando", 120)

# print(f"Первый игрок: {player1.name}, его здоровье: {player1.health}")
# print(f"Второй игрок: {player2.name}, его здоровье: {player2.health}")

player1.take_damage(20)
player2.take_damage(50)

player1.attack(player2, 40)